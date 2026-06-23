"""Smoke + correctness tests for the engine. Run with: pytest -q"""
from __future__ import annotations

import numpy as np

from app.data import mock_generator as mock
from app.engine.features import FEATURE_SPACE, featurize
from app.engine.forecasting import ImpactForecaster
from app.engine.optimization import ResourceRecommender


def _sample_event(**overrides):
    base = {
        "id": 1, "event_type": "unplanned", "event_cause": "accident",
        "priority": "High", "requires_road_closure": True, "corridor": "Hosur Road",
        "zone": "South", "junction": "Silk Board", "veh_type": "car",
        "start_datetime": "2025-03-04 09:30:00",
    }
    base.update(overrides)
    return base


def test_feature_width_is_stable():
    vec = featurize(_sample_event())
    assert vec.shape[0] == FEATURE_SPACE.dim
    assert vec.dtype == np.float32


def test_forecaster_predicts_in_range():
    df = mock.generate_events(n=300)
    events = [mock.event_to_dict(r) for _, r in df.iterrows()]
    fc = ImpactForecaster().fit(events, df["impact_index"].to_numpy())
    p = fc.predict(_sample_event())
    assert 0.0 <= p.impact_index <= 100.0
    assert 0.0 <= p.confidence <= 1.0


def test_high_impact_needs_more_officers_than_low():
    rec = ResourceRecommender(road_graph=mock.build_road_graph())
    low = rec.size_event(_sample_event(corridor="Non-corridor"), impact_index=10)
    high = rec.size_event(_sample_event(corridor="Outer Ring Road"), impact_index=90)
    assert high.officers >= low.officers
    assert high.officers <= 60  # capped


def test_lp_allocation_respects_budget():
    rec = ResourceRecommender(road_graph=mock.build_road_graph())
    df = mock.generate_events(n=10, seed=5)
    plans = [rec.size_event(mock.event_to_dict(r), float(r["impact_index"])) for _, r in df.iterrows()]
    weights = [1.0] * len(plans)
    budget = 15
    rationed = rec.allocate_global(plans, weights, officer_budget=budget)
    assert sum(p.officers for p in rationed) <= budget + 1  # rounding tolerance


def test_below_threshold_no_deployment():
    rec = ResourceRecommender()
    plan = rec.size_event(_sample_event(requires_road_closure=False, priority="Low"), impact_index=3)
    assert plan.officers == 0
    assert plan.barricades == 0
