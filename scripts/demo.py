"""
End-to-end demo — runs the WHOLE pipeline without starting a web server.

    python -m scripts.demo

Shows: forecast -> per-event sizing -> diversion routing -> budgeted LP allocation
-> post-event reconciliation -> online calibration -> supervised retrain trigger.
"""
from __future__ import annotations

import json
import logging

from app.data import mock_generator as mock
from app.engine.service import CongestionService

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demo")


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def main() -> None:
    svc = CongestionService(auto_train_size=800)

    banner("1) SINGLE-EVENT PLANS  (forecast -> resources -> diversions)")
    df = mock.generate_events(n=6, seed=99)
    for _, row in df.iterrows():
        ev = mock.event_to_dict(row)
        plan = svc.plan_event(ev)
        print(f"\nEvent {plan.event_id} | {ev['event_type']}/{ev['event_cause']} "
              f"| {ev['corridor']} @ {ev['junction']} | priority={ev['priority']} "
              f"| closure={ev['requires_road_closure']}")
        print(f"  -> impact={plan.impact_index:.1f}  officers={plan.officers}  "
              f"barricades={plan.barricades}  junctions={plan.affected_junctions}")
        print(f"     {plan.rationale}")
        for d in plan.diversions:
            print(f"     DIVERSION {d.from_node} -> {d.to_node}: "
                  f"{' > '.join(d.path)}  ({d.travel_time_min} min, "
                  f"+{d.detour_penalty_min} detour)")

    banner("2) BUDGETED ALLOCATION  (LP rations a finite officer force)")
    surge = mock.generate_events(n=12, seed=7)
    events = [mock.event_to_dict(r) for _, r in surge.iterrows()]
    unconstrained = svc.plan_batch(events)
    total_req = sum(p.officers for p in unconstrained)
    budget = max(1, int(total_req * 0.6))
    print(f"Total officers requested by 12 events: {total_req}; city budget: {budget}")
    rationed = svc.plan_batch(events, officer_budget=budget)
    granted = sum(p.officers for p in rationed)
    print(f"After LP rationing, officers granted: {granted} (<= budget {budget})")
    for p in sorted(rationed, key=lambda x: -x.impact_index)[:5]:
        print(f"  event {p.event_id}: impact {p.impact_index:.1f} -> {p.officers} officers")

    banner("3) FEEDBACK LOOP  (predicted vs actual -> calibrate -> retrain)")
    train_df = mock.generate_events(n=120, seed=321)
    preds: dict = {}
    for _, row in train_df.iterrows():
        ev = mock.event_to_dict(row)
        plan = svc.plan_event(ev)
        preds[plan.event_id] = plan.impact_index
    outcomes = mock.generate_outcomes(train_df, preds, seed=321)
    for _, o in outcomes.iterrows():
        svc.ingest_outcome(o["id"], o["actual_impact"], o["actual_officers"],
                           o["clearance_time_min"])
    summary = svc.run_feedback_cycle()
    print("Feedback summary:")
    print(json.dumps(summary, indent=2))

    banner("DONE")
    print("Model backend:", svc.forecaster.backend)


if __name__ == "__main__":
    main()
