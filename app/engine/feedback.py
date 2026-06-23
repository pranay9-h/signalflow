"""
Post-event learning system (the feedback loop).

Lifecycle
---------
1. When a plan is issued we log a PREDICTION record (impact + resources we recommended).
2. After the event closes, real-world telemetry (GPS/transit excess-delay index,
   resources actually consumed, clearance time) arrives as an OUTCOME record.
3. `reconcile()` joins the two by event id and produces:
     - supervised labels  -> appended to the training pool (automated labeling)
     - calibration update  -> per-corridor EWMA correction of the resource model
     - RL reward           -> reward = -(ALPHA*residual_congestion + BETA*resource_cost)
4. When enough fresh labels accumulate, the forecaster is retrained.

The supervised retrain and the online calibration both run for real here. The deep
RL policy-gradient retrain is described in the design doc; this module emits the
reward signal it would consume.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from app import config

logger = logging.getLogger(__name__)


@dataclass
class Prediction:
    event_id: Any
    corridor: str
    predicted_impact: float
    recommended_officers: int
    recommended_barricades: int
    features: dict[str, Any] = field(default_factory=dict)


@dataclass
class Outcome:
    event_id: Any
    actual_impact: float          # measured excess-delay index, 0..100
    actual_officers: int          # officers actually deployed
    clearance_time_min: float     # how long until normal flow resumed


@dataclass
class ReconResult:
    event_id: Any
    impact_error: float           # predicted - actual
    officer_gap: int              # recommended - actual
    reward: float                 # RL reward signal
    corridor: str


class FeedbackLoop:
    """Closes the loop between recommendations and reality."""

    def __init__(self, forecaster=None, recommender=None, log_path: Path = config.FEEDBACK_LOG):
        self.forecaster = forecaster
        self.recommender = recommender
        self.log_path = Path(log_path)
        self._predictions: dict[Any, Prediction] = {}
        self._outcomes: dict[Any, Outcome] = {}
        self._label_pool: list[tuple[dict[str, Any], float]] = []
        self._pending_labels: int = 0

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    def log_prediction(self, pred: Prediction) -> None:
        self._predictions[pred.event_id] = pred
        self._append_jsonl({"kind": "prediction", **asdict(pred)})

    def log_outcome(self, outcome: Outcome) -> None:
        self._outcomes[outcome.event_id] = outcome
        self._append_jsonl({"kind": "outcome", **asdict(outcome)})

    def _append_jsonl(self, record: Mapping[str, Any]) -> None:
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:  # pragma: no cover
            logger.error("Failed to persist feedback record: %s", exc)

    # ------------------------------------------------------------------ #
    # Reconciliation
    # ------------------------------------------------------------------ #
    def reconcile(self) -> list[ReconResult]:
        """Match closed events with their outcomes and emit learning signals."""
        results: list[ReconResult] = []
        corridor_errors: dict[str, list[float]] = defaultdict(list)

        for event_id, outcome in self._outcomes.items():
            pred = self._predictions.get(event_id)
            if pred is None:
                continue

            impact_error = pred.predicted_impact - outcome.actual_impact
            officer_gap = pred.recommended_officers - outcome.actual_officers

            # RL reward: penalize leftover congestion AND wasted manpower.
            residual_congestion = max(0.0, outcome.actual_impact - 5.0)  # 5 = acceptable floor
            resource_cost = outcome.actual_officers * (outcome.clearance_time_min / 60.0)
            reward = -(config.RL_ALPHA * residual_congestion + config.RL_BETA * resource_cost)

            results.append(
                ReconResult(
                    event_id=event_id,
                    impact_error=round(impact_error, 2),
                    officer_gap=officer_gap,
                    reward=round(reward, 3),
                    corridor=pred.corridor,
                )
            )

            # Automated labeling: the measured impact becomes a supervised target.
            if pred.features:
                self._label_pool.append((dict(pred.features), float(outcome.actual_impact)))
                self._pending_labels += 1

            # Track per-corridor *resource* mis-sizing (gap relative to deployed).
            denom = max(1, outcome.actual_officers)
            corridor_errors[pred.corridor].append(officer_gap / denom)

        self._update_calibration(corridor_errors)
        return results

    # ------------------------------------------------------------------ #
    # Online calibration of the resource model
    # ------------------------------------------------------------------ #
    def _update_calibration(self, corridor_errors: Mapping[str, Iterable[float]]) -> None:
        """
        EWMA nudge: if we systematically over-recommend officers on a corridor
        (positive mean gap), shrink its factor; if we under-recommend, grow it.
        """
        if self.recommender is None:
            return
        for corridor, errs in corridor_errors.items():
            errs = list(errs)
            if not errs:
                continue
            mean_gap = float(np.mean(errs))  # >0 => over-provisioned
            current = self.recommender.calibration.get(corridor, 1.0)
            # Move factor opposite to the gap, scaled by learning rate.
            target = current * (1.0 - np.clip(mean_gap, -0.5, 0.5))
            updated = (1 - config.CALIBRATION_LR) * current + config.CALIBRATION_LR * target
            self.recommender.calibration[corridor] = float(np.clip(updated, 0.4, 2.5))
            logger.info(
                "Calibrated %s: %.3f -> %.3f (mean gap %.2f)",
                corridor, current, self.recommender.calibration[corridor], mean_gap,
            )

    # ------------------------------------------------------------------ #
    # Supervised retrain trigger
    # ------------------------------------------------------------------ #
    def maybe_retrain(self, force: bool = False) -> bool:
        """Refit the forecaster once enough new labels have arrived."""
        if self.forecaster is None:
            return False
        if not force and self._pending_labels < config.RETRAIN_THRESHOLD:
            return False
        if len(self._label_pool) < 10:
            logger.info("Not enough labels in pool to retrain (%d).", len(self._label_pool))
            return False

        events = [feat for feat, _ in self._label_pool]
        targets = np.array([y for _, y in self._label_pool], dtype=np.float32)
        logger.info("Retraining forecaster on %d reconciled labels.", len(events))
        self.forecaster.fit(events, targets)
        self.forecaster.save()
        self._pending_labels = 0
        return True

    # ------------------------------------------------------------------ #
    # Reporting
    # ------------------------------------------------------------------ #
    @staticmethod
    def summarize(results: list[ReconResult]) -> dict[str, Any]:
        if not results:
            return {"events": 0}
        impact_err = np.array([r.impact_error for r in results])
        officer_gap = np.array([r.officer_gap for r in results])
        rewards = np.array([r.reward for r in results])
        return {
            "events": len(results),
            "impact_mae": round(float(np.mean(np.abs(impact_err))), 2),
            "impact_bias": round(float(np.mean(impact_err)), 2),
            "officer_gap_mean": round(float(np.mean(officer_gap)), 2),
            "mean_reward": round(float(np.mean(rewards)), 3),
        }
