"""
Train and persist the impact forecaster.

    python -m scripts.train --samples 4000
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from app import config
from app.data import mock_generator as mock
from app.engine.forecasting import ImpactForecaster

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the congestion-impact forecaster.")
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args()

    df = mock.generate_events(n=args.samples)
    events = [mock.event_to_dict(r) for _, r in df.iterrows()]
    y = df["impact_index"].to_numpy(dtype=np.float32)

    idx = np.arange(len(events))
    tr, te = train_test_split(idx, test_size=0.2, random_state=config.RANDOM_SEED)
    train_events = [events[i] for i in tr]
    test_events = [events[i] for i in te]

    fc = ImpactForecaster().fit(train_events, y[tr])
    preds = np.array([p.impact_index for p in fc.predict_batch(test_events)])

    mae = mean_absolute_error(y[te], preds)
    r2 = r2_score(y[te], preds)
    print(f"\nHoldout MAE : {mae:.2f} impact-points")
    print(f"Holdout R^2 : {r2:.3f}")

    fc.save()
    print(f"Saved model -> {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
