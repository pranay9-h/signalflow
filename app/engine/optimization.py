"""
Optimization & recommendation engine.

Turns a predicted `impact_index` into a concrete, defensible deployment plan:
manpower (traffic officers), barricades, and diversion routes. Three layers:

1. PER-EVENT SIZING  — a transparent traffic-engineering formula (queueing-flavoured)
   that says *how many* officers/barricades one event needs and *why*.

2. GLOBAL ALLOCATION — when many events compete for one finite city force, a linear
   program (scipy.optimize.linprog) distributes scarce officers to maximize
   priority-weighted coverage. Falls back to a provably-correct greedy if SciPy's
   solver is unavailable.

3. DIVERSION ROUTING — when a segment is closed, Dijkstra/A* over a PostGIS-style
   road graph (networkx here) returns the lowest-cost alternate route that avoids
   the closed edges.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np

from app import config

logger = logging.getLogger(__name__)

try:  # SciPy is in our base stack, but guard anyway.
    from scipy.optimize import linprog  # type: ignore

    _HAS_SCIPY = True
except Exception:  # noqa: BLE001
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Output containers
# --------------------------------------------------------------------------- #
@dataclass
class DiversionRoute:
    from_node: str
    to_node: str
    path: list[str]
    travel_time_min: float
    detour_penalty_min: float


@dataclass
class ResourcePlan:
    event_id: Any
    impact_index: float
    affected_junctions: int
    officers: int
    barricades: int
    diversions: list[DiversionRoute] = field(default_factory=list)
    rationale: str = ""

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["impact_index"] = round(self.impact_index, 2)
        return d


# --------------------------------------------------------------------------- #
# Per-event sizing
# --------------------------------------------------------------------------- #
class ResourceRecommender:
    """Sizes and allocates field resources from predicted impact."""

    def __init__(self, road_graph: nx.Graph | None = None) -> None:
        self.graph: nx.Graph = road_graph if road_graph is not None else nx.Graph()
        # Per-corridor multiplicative calibration factors, nudged by the feedback loop.
        self.calibration: dict[str, float] = {}

    # -- helpers -------------------------------------------------------- #
    def _corridor_factor(self, corridor: str) -> float:
        return config.CORRIDOR_FLOW_MULTIPLIER.get(corridor, 0.8)

    def _calibration_factor(self, corridor: str) -> float:
        return self.calibration.get(corridor, 1.0)

    def _estimate_affected_junctions(self, event: Mapping[str, Any]) -> int:
        """
        Use the road graph if the event's junction is known: a closure spills over
        to immediate neighbours. Otherwise fall back to a priority-based heuristic.
        """
        junction = str(event.get("junction", "")).strip()
        if junction and self.graph.has_node(junction):
            base = 1
            if bool(event.get("requires_road_closure", False)):
                base += self.graph.degree(junction)
            return int(base)
        # Heuristic fallback.
        prio = str(event.get("priority", "Low"))
        base = {"Low": 1, "Medium": 1, "High": 2, "Critical": 3}.get(prio, 1)
        if bool(event.get("requires_road_closure", False)):
            base += 1
        return base

    def size_event(self, event: Mapping[str, Any], impact_index: float) -> ResourcePlan:
        """
        Core sizing formula.

        excess_flow  = baseline_flow * corridor_factor * (impact/100)
        officers/jct = ceil(excess_flow / officer_throughput)
        officers     = officers/jct * affected_junctions  (peak-uplifted, calibrated)
        barricades   = closure ? approaches*per_approach + buffer
                               : ceil(impact/25)   # cones/lane-management for soft events
        """
        if not isinstance(event, Mapping):
            raise TypeError("event must be a mapping")
        impact = float(np.clip(impact_index, 0.0, 100.0))
        corridor = str(event.get("corridor", "Non-corridor"))
        closure = bool(event.get("requires_road_closure", False))

        affected = self._estimate_affected_junctions(event)

        if impact < config.IMPACT_DEPLOY_THRESHOLD and not closure:
            return ResourcePlan(
                event_id=event.get("id"),
                impact_index=impact,
                affected_junctions=affected,
                officers=0,
                barricades=0,
                rationale=(
                    f"Impact {impact:.1f} below deploy threshold "
                    f"{config.IMPACT_DEPLOY_THRESHOLD}; monitor only."
                ),
            )

        excess_flow = (
            config.BASELINE_JUNCTION_FLOW_VPH
            * self._corridor_factor(corridor)
            * (impact / 100.0)
        )
        officers_per_junction = max(1, math.ceil(excess_flow / config.OFFICER_THROUGHPUT_VPH))

        # Peak uplift.
        hour = _safe_hour(event)
        peak = (
            config.MORNING_PEAK[0] <= hour < config.MORNING_PEAK[1]
            or config.EVENING_PEAK[0] <= hour < config.EVENING_PEAK[1]
        )
        uplift = config.PEAK_IMPACT_UPLIFT if peak else 1.0

        officers = officers_per_junction * affected * uplift
        officers *= self._calibration_factor(corridor)
        officers = int(min(math.ceil(officers), config.MAX_OFFICERS_PER_EVENT))

        if closure:
            approaches = max(2, affected + 1)  # a sealed segment has >=2 approaches
            barricades = approaches * config.BARRICADES_PER_APPROACH + config.BARRICADE_BUFFER
        else:
            barricades = math.ceil(impact / 25.0)  # light lane channelization
        barricades = int(min(barricades, config.MAX_BARRICADES_PER_EVENT))

        rationale = (
            f"corridor={corridor} (x{self._corridor_factor(corridor):.2f}), "
            f"excess_flow≈{excess_flow:.0f} vph, "
            f"{officers_per_junction} officer(s)/junction x {affected} junction(s) "
            f"x peak {uplift:.2f} x cal {self._calibration_factor(corridor):.2f} "
            f"-> {officers} officers; {'closure' if closure else 'soft'} -> {barricades} barricades."
        )

        plan = ResourcePlan(
            event_id=event.get("id"),
            impact_index=impact,
            affected_junctions=affected,
            officers=officers,
            barricades=barricades,
            rationale=rationale,
        )

        if closure:
            plan.diversions = self.suggest_diversions(event)
        return plan

    # -- diversion routing --------------------------------------------- #
    def suggest_diversions(
        self, event: Mapping[str, Any], k: int = 1
    ) -> list[DiversionRoute]:
        """
        Find alternate routes around a closed junction using Dijkstra over the road
        graph, with the closed node (and its edges) removed. Edge weight = travel
        time in minutes.
        """
        junction = str(event.get("junction", "")).strip()
        if not junction or not self.graph.has_node(junction):
            return []

        neighbors = list(self.graph.neighbors(junction))
        if len(neighbors) < 2:
            return []

        # Build a graph with the closed junction removed.
        open_graph = self.graph.copy()
        open_graph.remove_node(junction)

        routes: list[DiversionRoute] = []
        # Re-route between the two highest-degree neighbours (main through-traffic).
        neighbors.sort(key=lambda n: self.graph.degree(n), reverse=True)
        src, dst = neighbors[0], neighbors[1]
        try:
            path = nx.shortest_path(open_graph, src, dst, weight="time_min")
            detour_time = nx.shortest_path_length(open_graph, src, dst, weight="time_min")
            # Baseline through the (now closed) junction for penalty comparison.
            try:
                base_time = (
                    self.graph[src][junction]["time_min"]
                    + self.graph[junction][dst]["time_min"]
                )
            except KeyError:
                base_time = detour_time
            routes.append(
                DiversionRoute(
                    from_node=src,
                    to_node=dst,
                    path=path,
                    travel_time_min=round(float(detour_time), 1),
                    detour_penalty_min=round(float(max(0.0, detour_time - base_time)), 1),
                )
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            logger.warning("No diversion path found around junction %s", junction)
        return routes[:k]

    # -- global allocation under scarcity ------------------------------ #
    def allocate_global(
        self,
        plans: Sequence[ResourcePlan],
        priority_weights: Sequence[float],
        officer_budget: int = config.DEFAULT_OFFICER_BUDGET,
    ) -> list[ResourcePlan]:
        """
        Distribute a finite officer budget across simultaneous events.

        LP:  maximize  sum_i  w_i * f_i           (priority-weighted coverage fraction)
             s.t.      sum_i  r_i * f_i <= B       (budget)
                       0 <= f_i <= 1
        where r_i = officers requested by event i, f_i = fraction granted.
        Granted officers_i = round(r_i * f_i).
        """
        requests = np.array([p.officers for p in plans], dtype=float)
        weights = np.array(priority_weights, dtype=float)
        if requests.sum() <= officer_budget or requests.sum() == 0:
            logger.info("Budget sufficient (%d req <= %d); no rationing needed.",
                        int(requests.sum()), officer_budget)
            return list(plans)

        fractions = self._solve_allocation(requests, weights, float(officer_budget))
        out: list[ResourcePlan] = []
        for plan, f, r in zip(plans, fractions, requests):
            granted = int(round(r * f))
            new_plan = ResourcePlan(**{**asdict(plan), "diversions": plan.diversions})
            new_plan.officers = granted
            new_plan.rationale += f" | rationed to {granted}/{int(r)} (coverage {f:.0%})."
            out.append(new_plan)
        return out

    def _solve_allocation(
        self, requests: np.ndarray, weights: np.ndarray, budget: float
    ) -> np.ndarray:
        n = len(requests)
        if _HAS_SCIPY:
            # linprog minimizes c^T f  -> minimize -(w) for maximization.
            res = linprog(
                c=-weights,
                A_ub=requests.reshape(1, -1),
                b_ub=[budget],
                bounds=[(0.0, 1.0)] * n,
                method="highs",
            )
            if res.success:
                return np.clip(res.x, 0.0, 1.0)
            logger.warning("LP solver failed (%s); using greedy fallback.", res.message)
        return self._greedy_allocation(requests, weights, budget)

    @staticmethod
    def _greedy_allocation(
        requests: np.ndarray, weights: np.ndarray, budget: float
    ) -> np.ndarray:
        """Fill events by descending weight-per-officer until budget exhausted."""
        n = len(requests)
        fractions = np.zeros(n)
        density = np.divide(
            weights, np.maximum(requests, 1e-9), out=np.zeros_like(weights), where=requests > 0
        )
        remaining = budget
        for idx in np.argsort(-density):
            r = requests[idx]
            if r <= 0:
                continue
            grant = min(r, remaining)
            fractions[idx] = grant / r
            remaining -= grant
            if remaining <= 0:
                break
        return fractions


def _safe_hour(event: Mapping[str, Any]) -> int:
    from app.engine.features import _hour_of  # local import to avoid cycle

    return _hour_of(event.get("start_datetime") or event.get("created_date"))
