"""
FastAPI application.

Run with:  uvicorn app.main:app --reload --port 8000
Docs at:   http://localhost:8000/docs
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from app import __version__
from app.engine.service import get_service
from app.schemas import (
    BatchPlanIn,
    DiversionOut,
    EventIn,
    FeedbackSummary,
    OutcomeIn,
    PlanOut,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="Event-Driven Congestion Management Engine",
    version=__version__,
    description="Forecasts event impact and optimizes traffic-resource deployment.",
)


def _plan_to_out(plan) -> PlanOut:
    return PlanOut(
        event_id=plan.event_id,
        impact_index=plan.impact_index,
        affected_junctions=plan.affected_junctions,
        officers=plan.officers,
        barricades=plan.barricades,
        diversions=[DiversionOut(**d.__dict__) for d in plan.diversions],
        rationale=plan.rationale,
    )


@app.on_event("startup")
def _warmup() -> None:
    # Train/load the model once at boot so the first request is fast.
    get_service()


@app.get("/health")
def health() -> dict[str, str]:
    svc = get_service()
    return {"status": "ok", "forecaster_backend": svc.forecaster.backend, "version": __version__}


@app.post("/plan", response_model=PlanOut)
def plan(event: EventIn) -> PlanOut:
    """Forecast impact and return a full deployment plan for one event."""
    try:
        plan = get_service().plan_event(event.to_engine_dict())
    except Exception as exc:  # noqa: BLE001 - surface as 400 with message
        raise HTTPException(status_code=400, detail=f"Planning failed: {exc}") from exc
    return _plan_to_out(plan)


@app.post("/plan/batch", response_model=list[PlanOut])
def plan_batch(payload: BatchPlanIn) -> list[PlanOut]:
    """Plan many concurrent events; optionally ration officers under a budget (LP)."""
    if not payload.events:
        raise HTTPException(status_code=400, detail="No events provided.")
    try:
        plans = get_service().plan_batch(
            [e.to_engine_dict() for e in payload.events],
            officer_budget=payload.officer_budget,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Batch planning failed: {exc}") from exc
    return [_plan_to_out(p) for p in plans]


@app.post("/outcome", status_code=202)
def outcome(payload: OutcomeIn) -> dict[str, str]:
    """Submit a post-event outcome for the learning loop."""
    get_service().ingest_outcome(
        payload.event_id, payload.actual_impact, payload.actual_officers,
        payload.clearance_time_min,
    )
    return {"status": "accepted", "event_id": str(payload.event_id)}


@app.post("/feedback/run", response_model=FeedbackSummary)
def run_feedback() -> FeedbackSummary:
    """Reconcile predictions vs outcomes, recalibrate, and retrain if warranted."""
    summary = get_service().run_feedback_cycle()
    return FeedbackSummary(**summary)
