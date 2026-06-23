"""
Pydantic schemas for the API surface. Mirrors the DATASET SCHEMA REFERENCE so the
request body maps 1:1 onto a raw event record.

(Requires `pydantic`, installed via requirements.txt — the engine itself does not
depend on pydantic, only this API layer does.)
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class EventIn(BaseModel):
    """A single event, matching the dataset schema. Most fields are optional so the
    endpoint tolerates the partial records typical of a real-time feed."""

    id: Optional[int] = Field(default=None, description="Event identifier")
    client_id: Optional[int] = None
    kgid: Optional[str] = None

    event_type: str = Field(default="unplanned", examples=["planned", "unplanned"])
    event_cause: str = Field(default="vehicle_breakdown", examples=["accident", "pot_holes"])
    priority: str = Field(default="Low", examples=["Low", "Medium", "High", "Critical"])
    requires_road_closure: bool = False

    latitude: Optional[float] = None
    longitude: Optional[float] = None
    corridor: str = Field(default="Non-corridor", examples=["Tumkur Road", "Non-corridor"])
    zone: Optional[str] = "Central"
    junction: Optional[str] = None
    police_station: Optional[str] = None

    start_datetime: Optional[str] = None
    end_datetime: Optional[str] = None
    created_date: Optional[str] = None
    closed_datetime: Optional[str] = None

    description: Optional[str] = None
    veh_type: Optional[str] = "na"

    def to_engine_dict(self) -> dict[str, Any]:
        return self.model_dump()


class DiversionOut(BaseModel):
    from_node: str
    to_node: str
    path: list[str]
    travel_time_min: float
    detour_penalty_min: float


class PlanOut(BaseModel):
    event_id: Optional[int] = None
    impact_index: float
    affected_junctions: int
    officers: int
    barricades: int
    diversions: list[DiversionOut] = []
    rationale: str


class BatchPlanIn(BaseModel):
    events: list[EventIn]
    officer_budget: Optional[int] = Field(
        default=None, description="If set, ration officers across events via the LP."
    )


class OutcomeIn(BaseModel):
    event_id: int
    actual_impact: float = Field(ge=0, le=100)
    actual_officers: int = Field(ge=0)
    clearance_time_min: float = Field(ge=0)


class FeedbackSummary(BaseModel):
    events: int
    impact_mae: Optional[float] = None
    impact_bias: Optional[float] = None
    officer_gap_mean: Optional[float] = None
    mean_reward: Optional[float] = None
    retrained: Optional[bool] = None
    calibration: dict[str, float] = {}
