# SignalFlow — Event-Driven Congestion Intelligence

> Quantify the traffic impact of any planned or unplanned event **before** it happens,
> deploy officers / barricades / diversions by **math instead of gut feel**, and let the
> system **learn from every event** through a closed post-event feedback loop.

[![python](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![stack](https://img.shields.io/badge/stack-FastAPI%20%7C%20XGBoost%20%7C%20SciPy%20%7C%20NetworkX-success)]()

---

## 1. The Problem

City traffic control reacts to congestion *after* it forms. Planned events (matches,
rallies, VIP movement) and unplanned ones (breakdowns, potholes, waterlogging,
accidents) are handled by experience and intuition. There is no quantitative answer to
the three questions that matter:

1. **How bad will this event be?**
2. **Exactly how many officers, barricades, and which diversions does it need?**
3. **Were we right last time — and how do we get better?**

## 2. Our Solution

A three-stage engine behind a single API:

| Stage | What it does | How |
|-------|--------------|-----|
| **Forecast** | Predicts a `impact_index` (0–100 congestion severity) per event in advance | Gradient-boosted trees (XGBoost → sklearn fallback) over spatial-temporal features |
| **Optimize** | Converts impact into a concrete deployment plan | Queueing-based **sizing formula** + **Linear Program** (SciPy) for city-wide rationing + **Dijkstra/A\*** (NetworkX) for diversions |
| **Learn** | Compares predicted vs actual outcomes and improves | Automated labeling → supervised retrain, per-corridor **online calibration**, and an **RL reward signal** |

Every recommendation ships with a human-readable `rationale` string, because traffic
police need to *trust* the number, not just receive it.

## 3. Tech Stack

- **API:** FastAPI + Pydantic v2 + Uvicorn
- **ML:** XGBoost (auto-detected) or scikit-learn HistGradientBoosting fallback
- **Optimization:** SciPy `linprog` (HiGHS) with a provably-correct greedy fallback
- **Routing / Geospatial:** NetworkX road graph (PostGIS-ready model)
- **Data:** pandas / NumPy; a deterministic mock generator for instant demos

> The **core engine depends only on the scientific-Python stack**, so it runs even
> without XGBoost, PuLP, or FastAPI installed. Those are optional accelerators.

## 4. High-Level Architecture

```
        Planned feeds                Unplanned feeds
   (event APIs, sports,          (social stream, transit
    permits, web scrape)          APIs, GPS/map, 112 calls)
            \                            /
             \                          /
              v                        v
        ┌─────────────────────────────────────┐
        │     Ingestion (Kafka topics)         │
        │  raw.events.planned / .unplanned     │
        └───────────────┬─────────────────────┘
                        v
        ┌─────────────────────────────────────┐
        │  Stream processor (Spark/Flink)      │
        │  dedupe • geofence • enrich (PostGIS)│
        └───────────────┬─────────────────────┘
                        v
        ┌─────────────────────────────────────┐
        │        CongestionService            │
        │  Forecaster → Recommender → Plan     │
        └──────┬───────────────────────┬──────┘
               v                        v
        Deployment plan            Prediction log
        (officers, barricades,         │
         diversions)                   v
               │            ┌────────────────────┐
        actual outcomes ───▶│   FeedbackLoop     │
        (GPS delay index,   │ reconcile→calibrate│
         resources used)    │   →retrain (RL)    │
                            └─────────┬──────────┘
                                      └──▶ better model next event
```

---

## 5. Repository Layout

```
traffic-congestion-system/
├── app/
│   ├── config.py              # every tunable constant, documented
│   ├── schemas.py             # Pydantic request/response models (dataset schema)
│   ├── main.py                # FastAPI app  (uvicorn app.main:app)
│   ├── engine/
│   │   ├── features.py        # deterministic feature builder (no train/serve skew)
│   │   ├── forecasting.py     # ImpactForecaster (XGBoost/sklearn)
│   │   ├── optimization.py    # sizing + LP allocation + Dijkstra diversions
│   │   ├── feedback.py        # reconcile / calibrate / retrain / RL reward
│   │   └── service.py         # orchestrator used by API *and* demo
│   └── data/
│       └── mock_generator.py  # schema-faithful events + road graph + outcomes
├── scripts/
│   ├── demo.py                # full pipeline, NO server needed
│   └── train.py               # train + holdout metrics + persist
├── tests/test_engine.py
└── requirements.txt
```

---

## 6. Instructions to Run

### Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Option A — Run the full pipeline with no server (fastest demo)

```bash
python -m scripts.demo
```

This forecasts impact for sample events, sizes officers/barricades, computes
diversions, rations a finite force with the LP, then runs a feedback cycle that
recalibrates and retrains. Prints everything to the console.

### Option B — Train explicitly (optional; the API auto-trains on first boot)

```bash
python -m scripts.train --samples 4000
# Holdout MAE : ~3.6 impact-points   Holdout R^2 : ~0.93
```

### Option C — Run the API server

```bash
uvicorn app.main:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs
```

### Trigger a sample API request

```bash
# Plan a single event
curl -s -X POST http://localhost:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "id": 5001,
    "event_type": "unplanned",
    "event_cause": "accident",
    "priority": "High",
    "requires_road_closure": true,
    "corridor": "Hosur Road",
    "zone": "South",
    "junction": "Silk Board",
    "veh_type": "car",
    "start_datetime": "2025-03-04 09:30:00"
  }' | python -m json.tool
```

```bash
# Submit the real outcome, then run the learning cycle
curl -s -X POST http://localhost:8000/outcome \
  -H "Content-Type: application/json" \
  -d '{"event_id":5001,"actual_impact":58.0,"actual_officers":6,"clearance_time_min":45}'

curl -s -X POST http://localhost:8000/feedback/run | python -m json.tool
```

### Run tests

```bash
pip install pytest && pytest -q
```

---

## 7. The Math, Briefly

**Sizing (per event).** With predicted impact `I ∈ [0,100]`:

```
excess_flow      = baseline_flow · corridor_factor · (I/100)        [veh/hour]
officers/junction = ⌈ excess_flow / officer_throughput ⌉
officers          = officers/junction · affected_junctions · peak_uplift · calibration
barricades        = closure ? approaches·per_approach + buffer : ⌈ I/25 ⌉
```

**City-wide rationing (LP).** With requests `rᵢ`, value `wᵢ = priority·impact`, budget `B`:

```
maximize   Σ wᵢ·fᵢ        subject to   Σ rᵢ·fᵢ ≤ B,   0 ≤ fᵢ ≤ 1
granted_i = round(rᵢ · fᵢ)
```

**Diversion.** Remove the closed junction from the road graph, run Dijkstra on
`time_min`-weighted edges, return the lowest-cost alternate path + detour penalty.

**Feedback.** `reward = −(α·residual_congestion + β·resource_cost)`; per-corridor
calibration factors are nudged by EWMA toward eliminating systematic over/under-staffing;
reconciled outcomes become labels that trigger a supervised retrain.
