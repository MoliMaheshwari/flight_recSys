"""
Phase 4: Feature Engineering  ⭐⭐⭐⭐⭐

Engineer 100+ features across 7 categories from the preprocessed flat DataFrame.
Column names match the output of preprocessing.py (RAW_TO_CLEAN mapping).

Categories:
  1. Time        — departure hour, day-of-week, morning/red-eye/business/weekend
  2. Pricing     — price, taxes, log-price, tax percentage
  3. Flight      — airline, cabin, stops, seats, baggage
  4. Route       — round-trip, domestic/international, origin, destination
  5. Traveler    — VIP, frequent flyer, nationality, company, self-booked
  6. Group-wise  ⭐ price/duration rank, percentile, diff-from-best, is_cheapest
  7. Interaction — VIP×Cabin, VIP×Price, FF×Airline, Price×Duration
"""

import pandas as pd
import numpy as np
from typing import List

from src.utils import MAJOR_AIRLINES


class FlightFeatureEngineer:
    """Engineers features for flight ranking models."""

    # Columns that are IDs / targets / non-features
    NON_FEATURE_COLS = {
        "ranker_id", "flight_id", "profile_id", "selected",
        "departure_at", "arrival_at", "search_route",
        "airline", "origin", "destination", "frequent_flyer",
        "operating_carrier", "flight_number",
    }

    def __init__(self):
        self.features_df: pd.DataFrame | None = None
        self._feature_cols: List[str] = []

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run the full feature engineering pipeline.

        Args:
            df: Clean DataFrame from FlightDataPreprocessor.

        Returns:
            DataFrame with all engineered features appended.
        """
        out = df.copy()
        out = self._time_features(out)
        out = self._pricing_features(out)
        out = self._flight_features(out)
        out = self._route_features(out)
        out = self._traveler_features(out)
        out = self._group_features(out)     # ⭐ most important
        out = self._interaction_features(out)
        self.features_df = out
        self._feature_cols = self.get_feature_columns(out)
        return out

    # ── 1. Time features ─────────────────────────────────────────────────────────

    def _time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "departure_at" not in df.columns:
            return df
        dep = pd.to_datetime(df["departure_at"], errors="coerce")
        df["dep_hour"]      = dep.dt.hour.fillna(-1).astype(int)
        df["dep_day"]       = dep.dt.day.fillna(-1).astype(int)
        df["dep_month"]     = dep.dt.month.fillna(-1).astype(int)
        df["dep_weekday"]   = dep.dt.dayofweek.fillna(-1).astype(int)
        df["is_morning"]    = ((dep.dt.hour >= 5)  & (dep.dt.hour < 12)).astype(int)
        df["is_evening"]    = ((dep.dt.hour >= 17) & (dep.dt.hour < 23)).astype(int)
        df["is_red_eye"]    = ((dep.dt.hour >= 23) | (dep.dt.hour < 5)).astype(int)
        df["is_biz_hours"]  = ((dep.dt.hour >= 9)  & (dep.dt.hour <= 17)).astype(int)
        df["is_weekend"]    = (dep.dt.dayofweek >= 5).astype(int)
        df["is_rush_hour"]  = (
            ((dep.dt.hour >= 7) & (dep.dt.hour < 9)) |
            ((dep.dt.hour >= 17) & (dep.dt.hour < 19))
        ).astype(int)
        return df

    # ── 2. Pricing features ──────────────────────────────────────────────────────

    def _pricing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "total_price" not in df.columns:
            return df
        df["log_price"]     = np.log1p(df["total_price"])
        df["price_per_min"] = (df["total_price"] / df["duration_min"].replace(0, np.nan)).fillna(0)
        if "taxes" in df.columns:
            df["tax_pct"] = (df["taxes"] / df["total_price"].replace(0, np.nan) * 100).fillna(0).clip(0, 100)
        return df

    # ── 3. Flight features ───────────────────────────────────────────────────────

    def _flight_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "airline" in df.columns:
            df["is_major_airline"] = df["airline"].isin(MAJOR_AIRLINES.keys()).astype(int)
        if "cabin_class" in df.columns:
            df["cabin_int"] = df["cabin_class"].fillna(1).astype(int)
            df["is_business_or_first"] = (df["cabin_int"] >= 2).astype(int)
        if "num_stops" in df.columns:
            df["is_direct"] = (df["num_stops"] == 0).astype(int)
        if "seats_available" in df.columns:
            df["low_seats"] = (df["seats_available"] <= 3).astype(int)
        if "baggage_quantity" in df.columns:
            df["has_baggage"] = (df["baggage_quantity"] > 0).astype(int)
        return df

    # ── 4. Route features ────────────────────────────────────────────────────────

    def _route_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "is_round_trip" not in df.columns and "search_route" in df.columns:
            df["is_round_trip"] = df["search_route"].str.contains("/", na=False).astype(int)
        if "is_round_trip" in df.columns:
            df["is_one_way"] = (1 - df["is_round_trip"].astype(int))
        return df

    # ── 5. Traveler features ─────────────────────────────────────────────────────

    def _traveler_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "is_vip" in df.columns:
            df["traveler_vip"] = df["is_vip"].astype(int)
        if "frequent_flyer" in df.columns:
            df["has_ff"] = (df["frequent_flyer"] != "NONE").astype(int)
            if "airline" in df.columns:
                ff = df["frequent_flyer"].fillna("").astype(str)
                air = df["airline"].fillna("").astype(str)
                # Frequent flyer field holds slash-separated airline codes e.g. "SU/S7"
                df["ff_matches_airline"] = [
                    int(a != "" and a in f.split("/"))
                    for f, a in zip(ff, air)
                ]
            else:
                df["ff_matches_airline"] = 0
        if "by_self" in df.columns:
            df["is_self_booked"] = df["by_self"].astype(int)
        if "corporate_tariff" in df.columns:
            df["has_corp_tariff"] = (df["corporate_tariff"] != -1).astype(int)
        return df

    # ── 6. Group-wise (per-session) features ⭐⭐⭐⭐⭐ ─────────────────────────────

    def _group_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "ranker_id" not in df.columns:
            return df
        g = df.groupby("ranker_id")

        # Price
        if "total_price" in df.columns:
            df["price_rank"]        = g["total_price"].rank(method="min", ascending=True)
            df["price_pct"]         = g["total_price"].rank(pct=True)
            df["min_price"]         = g["total_price"].transform("min")
            df["max_price"]         = g["total_price"].transform("max")
            df["mean_price"]        = g["total_price"].transform("mean")
            df["price_diff_min"]    = df["total_price"] - df["min_price"]
            df["price_diff_mean"]   = df["total_price"] - df["mean_price"]
            df["is_cheapest"]       = (df["price_rank"] == 1).astype(int)

        # Duration
        if "duration_min" in df.columns:
            df["dur_rank"]          = g["duration_min"].rank(method="min", ascending=True)
            df["dur_pct"]           = g["duration_min"].rank(pct=True)
            df["min_duration"]      = g["duration_min"].transform("min")
            df["dur_diff_min"]      = df["duration_min"] - df["min_duration"]
            df["is_fastest"]        = (df["dur_rank"] == 1).astype(int)

        # Cabin
        if "cabin_int" in df.columns:
            df["cabin_rank"]        = g["cabin_int"].rank(method="min", ascending=False)
            df["cabin_pct"]         = g["cabin_int"].rank(pct=True)

        # Session size
        df["session_size"]          = g["ranker_id"].transform("count")
        df["session_difficulty"]    = df["session_size"] / 10.0

        return df

    # ── 7. Interaction features ──────────────────────────────────────────────────

    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "traveler_vip" in df.columns:
            if "cabin_int" in df.columns:
                df["vip_x_cabin"]   = df["traveler_vip"] * df["cabin_int"]
            if "total_price" in df.columns:
                df["vip_x_price"]   = df["traveler_vip"] * (df["total_price"] / 1000)
            if "price_rank" in df.columns:
                df["vip_x_rank"]    = df["traveler_vip"] * df["price_rank"]
        if "total_price" in df.columns and "duration_min" in df.columns:
            df["price_x_dur"]       = (df["total_price"] / 1000) * (df["duration_min"] / 60)
        if "is_morning" in df.columns and "is_biz_hours" in df.columns:
            df["morning_x_biz"]     = df["is_morning"] * df["is_biz_hours"]
        if "has_corp_tariff" in df.columns and "is_major_airline" in df.columns:
            df["corp_x_major"]      = df["has_corp_tariff"] * df["is_major_airline"]
        return df

    # ── Utilities ────────────────────────────────────────────────────────────────

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Return model-ready numeric feature column names."""
        exclude = self.NON_FEATURE_COLS
        return [
            c for c in df.columns
            if c not in exclude
            and df[c].dtype in (np.float64, np.float32, np.int64, np.int32, np.int8, np.uint8, int, float)
            and not c.startswith("_")
        ]

    def print_feature_summary(self):
        if self.features_df is None:
            print("No features engineered yet.")
            return
        df = self.features_df
        cats = {
            "Time":       [c for c in df if c.startswith(("dep_", "is_morning", "is_evening", "is_red_eye", "is_biz", "is_weekend", "is_rush"))],
            "Pricing":    [c for c in df if c in ("log_price", "tax_pct", "price_per_min")],
            "Flight":     [c for c in df if c in ("is_major_airline", "cabin_int", "is_business_or_first", "is_direct", "low_seats", "has_baggage")],
            "Route":      [c for c in df if c in ("is_round_trip", "is_one_way")],
            "Traveler":   [c for c in df if c in ("traveler_vip", "has_ff", "ff_matches_airline", "is_self_booked", "has_corp_tariff")],
            "Group-wise": [c for c in df if any(c.startswith(p) for p in ("price_rank", "price_pct", "min_price", "max_price", "mean_price", "price_diff", "is_cheapest", "dur_rank", "dur_pct", "min_dur", "dur_diff", "is_fastest", "cabin_rank", "session"))],
            "Interaction":[c for c in df if "_x_" in c or c == "price_x_dur" or c == "morning_x_biz" or c == "corp_x_major"],
        }
        print("=" * 60)
        print("FEATURE ENGINEERING SUMMARY")
        print("=" * 60)
        print(f"Total columns  : {len(df.columns)}")
        print(f"Feature columns: {len(self._feature_cols)}")
        for cat, cols in cats.items():
            print(f"  {cat:<12}: {len(cols)} — {cols[:4]}{'…' if len(cols)>4 else ''}")
        print("=" * 60)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience wrapper: engineer all features.

    Args:
        df: Clean DataFrame from preprocess_flights().

    Returns:
        DataFrame with all engineered features.
    """
    eng = FlightFeatureEngineer()
    out = eng.engineer_features(df)
    eng.print_feature_summary()
    return out
