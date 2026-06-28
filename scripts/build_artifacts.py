"""
Build artifacts: trains the ranker and writes processed data.

Produces:
  models/best_ranker.pkl       — best ranking model
  models/feature_names.pkl     — feature column order used by the model
  data/processed/flights_eda.parquet     — processed sample for /analytics
  data/processed/train_processed.parquet — processed train sample
  data/processed/test_processed.parquet  — processed test sample

Usage:
    ./venv/bin/python scripts/build_artifacts.py --sessions 20000
"""

import os
import sys
import pickle
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing import preprocess_flights
from src.feature_engineering import FlightFeatureEngineer
from src.ranking import RankingModelTrainer


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(n_sessions: int):
    data_dir = os.path.join(ROOT, "data", "processed")
    models_dir = os.path.join(ROOT, "models")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    print(f"Loading train.parquet ...")
    raw = pd.read_parquet(os.path.join(ROOT, "dataset", "train.parquet"))
    print(f"  full shape: {raw.shape}")

    ids = raw["ranker_id"].drop_duplicates()
    sample_ids = ids.sample(min(n_sessions, len(ids)), random_state=42)
    raw = raw[raw["ranker_id"].isin(sample_ids)].copy()
    print(f"  sampled: {raw.shape} across {raw['ranker_id'].nunique():,} sessions")

    print("Preprocessing ...")
    clean = preprocess_flights(raw)

    # Save processed sample for analytics endpoint
    clean.to_parquet(os.path.join(data_dir, "flights_eda.parquet"), index=False)
    print(f"  wrote data/processed/flights_eda.parquet")

    print("Feature engineering ...")
    eng = FlightFeatureEngineer()
    features = eng.engineer_features(clean).sort_values("ranker_id").reset_index(drop=True)

    # Grouped split
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(features, groups=features["ranker_id"]))
    train_df = features.iloc[tr_idx].sort_values("ranker_id").reset_index(drop=True)
    test_df = features.iloc[te_idx].sort_values("ranker_id").reset_index(drop=True)

    train_df.to_parquet(os.path.join(data_dir, "train_processed.parquet"), index=False)
    test_df.to_parquet(os.path.join(data_dir, "test_processed.parquet"), index=False)
    print(f"  train: {train_df.shape} | test: {test_df.shape}")

    print("Training models ...")
    trainer = RankingModelTrainer(random_state=42)
    X_tr, y_tr, g_tr = trainer.prepare_data(train_df, target_col="selected")
    X_te, y_te, g_te = trainer.prepare_data(test_df, target_col="selected")

    trainer.train_baseline_models(X_tr, y_tr, g_tr)
    trainer.train_ranking_models(X_tr, y_tr, g_tr)

    results = trainer.evaluate_models(X_te, y_te, g_te)
    results_df = pd.DataFrame(results).T.sort_values("ndcg@3", ascending=False)
    print("\n=== LEADERBOARD (NDCG@3) ===")
    print(results_df.round(4))

    best_name = results_df.index[0]
    best_model = trainer.models[best_name]

    with open(os.path.join(models_dir, "best_ranker.pkl"), "wb") as f:
        pickle.dump(best_model, f)
    with open(os.path.join(models_dir, "feature_names.pkl"), "wb") as f:
        pickle.dump(trainer.feature_names, f)

    print(f"\nSaved best model: {best_name} -> models/best_ranker.pkl")
    print(f"Saved {len(trainer.feature_names)} feature names -> models/feature_names.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=20000,
                        help="Number of search sessions to sample for training.")
    args = parser.parse_args()
    main(args.sessions)
