"""
Service layer: the single orchestrator used by BOTH the FastAPI app and the CLI demo.

Responsibilities
  * Lazy-load (or auto-train) the impact forecaster.
  * Hold the shared road graph and recommender (with live calibration).
  * Expose `plan_event` / `plan_batch` (forecast -> size -> divert -> log prediction).
  * Expose `ingest_outcome` and `run_feedback_cycle` for the learning loop.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np

from app import config
from app.data import mock_generator as mock
from app.engine.feedback import FeedbackLoop, Outcome, Prediction
from app.engine.forecasting import ImpactForecaster
from app.engine.optimization import ResourcePlan, ResourceRecommender

logger = logging.getLogger(__name__)


class CongestionService:
    """Stateful singleton wiring the whole engine together."""

    def __init__(self, auto_train_size: int = 600) -> None:
        self.graph = mock.build_road_graph()
        self.recommender = ResourceRecommender(road_graph=self.graph)
        self.forecaster = self._load_or_train(auto_train_size)
        self.feedback = FeedbackLoop(
            forecaster=self.forecaster, recommender=self.recommender
        )

    # ------------------------------------------------------------------ #
    # Bootstrapping
    # ------------------------------------------------------------------ #
    def _load_or_train(self, n: int) -> ImpactForecaster:
        try:
            fc = ImpactForecaster.load()
            logger.info("Loaded persisted forecaster.")
            return fc
        except (FileNotFoundError, RuntimeError) as exc:
            logger.info("No usable model on disk (%s); training on mock data.", exc)
            df = mock.generate_events(n=n)
            events = [mock.event_to_dict(r) for _, r in df.iterrows()]
            targets = df["impact_index"].to_numpy(dtype=np.float32)
            fc = ImpactForecaster().fit(events, targets)
            fc.save()
            return fc

    # ------------------------------------------------------------------ #
    # Planning
    # ------------------------------------------------------------------ #
    def plan_event(self, event: Mapping[str, Any], log: bool = True) -> ResourcePlan:
        pred = self.forecaster.predict(event)
        plan = self.recommender.size_event(event, pred.impact_index)

        if log:
            self.feedback.log_prediction(
                Prediction(
                    event_id=event.get("id"),
                    corridor=str(event.get("corridor", "Non-corridor")),
                    predicted_impact=pred.impact_index,
                    recommended_officers=plan.officers,
                    recommended_barricades=plan.barricades,
                    features=dict(event),
                )
            )
        return plan

    def plan_batch(
        self, events: list[Mapping[str, Any]], officer_budget: int | None = None
    ) -> list[ResourcePlan]:
        plans = [self.plan_event(e) for e in events]
        if officer_budget is not None:
            # Coverage value = priority weight x predicted impact: the LP should
            # protect the events that are both high-priority AND high-impact.
            weights = [
                config.PRIORITY_WEIGHT.get(str(e.get("priority", "Low")), 1.0)
                * (p.impact_index / 50.0 + 0.5)
                for e, p in zip(events, plans)
            ]
            plans = self.recommender.allocate_global(plans, weights, officer_budget)
        return plans

    # ------------------------------------------------------------------ #
    # Feedback
    # ------------------------------------------------------------------ #
    def ingest_outcome(
        self, event_id: Any, actual_impact: float, actual_officers: int,
        clearance_time_min: float,
    ) -> None:
        self.feedback.log_outcome(
            Outcome(
                event_id=event_id,
                actual_impact=float(actual_impact),
                actual_officers=int(actual_officers),
                clearance_time_min=float(clearance_time_min),
            )
        )

    def run_feedback_cycle(self) -> dict[str, Any]:
        results = self.feedback.reconcile()
        retrained = self.feedback.maybe_retrain()
        summary = self.feedback.summarize(results)
        summary["retrained"] = retrained
        summary["calibration"] = dict(self.recommender.calibration)
        return summary


# Module-level singleton (FastAPI imports this).
_service: CongestionService | None = None


def get_service() -> CongestionService:
    global _service
    if _service is None:
        _service = CongestionService()
    return _service
