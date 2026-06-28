"""
Phase 15: Corporate Analytics Dashboard  ⭐⭐⭐⭐⭐

Aggregates travel data into business metrics:
  - Average spend, policy compliance rate
  - Cabin usage breakdown
  - Top airlines used
  - Cost savings vs. always choosing cheapest
  - Selection behavior patterns
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional


class TravelAnalytics:
    """Computes corporate travel analytics from flight selection data."""

    def __init__(self, df: pd.DataFrame):
        """
        Args:
            df: Full flights DataFrame with 'selected' column.
        """
        self.df = df
        self._selected = df[df["selected"] == 1].copy() if "selected" in df.columns else df.copy()

    # ── Public API ─────────────────────────────────────────────────────────────

    def summary(self) -> Dict[str, Any]:
        """Return a dictionary of high-level business metrics."""
        df = self.df
        sel = self._selected

        total_sessions = df["ranker_id"].nunique() if "ranker_id" in df.columns else 0
        total_flights_shown = len(df)
        total_booked = len(sel)

        metrics = {
            "total_sessions":        total_sessions,
            "total_flights_shown":   total_flights_shown,
            "total_booked":          total_booked,
            "selection_rate_pct":    round(total_booked / max(total_flights_shown, 1) * 100, 2),
        }

        if "total_price" in sel.columns:
            metrics["avg_spend"]        = round(sel["total_price"].mean(), 2)
            metrics["median_spend"]     = round(sel["total_price"].median(), 2)
            metrics["total_spend"]      = round(sel["total_price"].sum(), 2)
            metrics["min_spend"]        = round(sel["total_price"].min(), 2)
            metrics["max_spend"]        = round(sel["total_price"].max(), 2)

        if "duration_min" in sel.columns:
            metrics["avg_duration_min"] = round(sel["duration_min"].mean(), 1)

        if "num_stops" in sel.columns:
            metrics["pct_direct"]       = round((sel["num_stops"] == 0).mean() * 100, 1)

        if "cabin_class" in sel.columns:
            cabin_map = {1: "Economy", 2: "Business", 3: "First", 4: "PremiumEconomy"}
            cabin_dist = sel["cabin_class"].map(cabin_map).value_counts(normalize=True) * 100
            metrics["cabin_distribution"] = cabin_dist.round(1).to_dict()

        # Policy compliance: % selected flights that are cheapest in session
        if "ranker_id" in df.columns and "total_price" in df.columns:
            min_prices = df.groupby("ranker_id")["total_price"].min().rename("min_price")
            sel_with_min = sel.merge(min_prices, on="ranker_id", how="left")
            pct_cheapest = (sel_with_min["total_price"] == sel_with_min["min_price"]).mean() * 100
            metrics["pct_chose_cheapest"] = round(pct_cheapest, 1)

            # Savings potential: difference from cheapest when not chosen
            sel_with_min["extra_spend"] = sel_with_min["total_price"] - sel_with_min["min_price"]
            metrics["avg_extra_spend_vs_cheapest"] = round(sel_with_min["extra_spend"].mean(), 2)
            metrics["total_savings_potential"]      = round(sel_with_min["extra_spend"].sum(), 2)

        return metrics

    def top_airlines(self, n: int = 10) -> pd.DataFrame:
        """Most frequently selected airlines."""
        if "airline" not in self._selected.columns:
            return pd.DataFrame()
        return (
            self._selected["airline"]
            .value_counts()
            .head(n)
            .reset_index()
            .rename(columns={"index": "airline", "airline": "count"})
        )

    def top_routes(self, n: int = 10) -> pd.DataFrame:
        """Most frequently selected routes."""
        if "search_route" not in self._selected.columns:
            return pd.DataFrame()
        return (
            self._selected["search_route"]
            .value_counts()
            .head(n)
            .reset_index()
            .rename(columns={"index": "search_route", "search_route": "count"})
        )

    def spend_by_company(self) -> pd.DataFrame:
        """Average spend per company."""
        if "company_id" not in self._selected.columns or "total_price" not in self._selected.columns:
            return pd.DataFrame()
        return (
            self._selected.groupby("company_id")["total_price"]
            .agg(["mean", "sum", "count"])
            .rename(columns={"mean": "avg_price", "sum": "total_spend", "count": "bookings"})
            .sort_values("total_spend", ascending=False)
            .reset_index()
        )

    def selection_by_price_rank(self) -> pd.DataFrame:
        """Distribution of which price rank gets selected."""
        if "ranker_id" not in self.df.columns or "total_price" not in self.df.columns:
            return pd.DataFrame()
        df = self.df.copy()
        df["price_rank"] = df.groupby("ranker_id")["total_price"].rank(method="min", ascending=True)
        sel = df[df["selected"] == 1] if "selected" in df.columns else df
        rank_dist = sel["price_rank"].value_counts().sort_index().head(10).reset_index()
        rank_dist.columns = ["price_rank", "count"]
        rank_dist["pct"] = (rank_dist["count"] / rank_dist["count"].sum() * 100).round(1)
        return rank_dist

    def vip_vs_non_vip(self) -> pd.DataFrame:
        """Compare spend and behavior between VIP and non-VIP travelers."""
        if "is_vip" not in self._selected.columns:
            return pd.DataFrame()
        cols = ["total_price", "duration_min", "num_stops", "cabin_class"]
        available = [c for c in cols if c in self._selected.columns]
        return (
            self._selected.groupby("is_vip")[available]
            .mean()
            .round(2)
            .reset_index()
        )

    def monthly_spend_trend(self) -> pd.DataFrame:
        """Monthly spend trend from departure dates."""
        if "departure_at" not in self._selected.columns or "total_price" not in self._selected.columns:
            return pd.DataFrame()
        sel = self._selected.copy()
        sel["month"] = pd.to_datetime(sel["departure_at"], errors="coerce").dt.to_period("M")
        return (
            sel.groupby("month")["total_price"]
            .agg(["sum", "mean", "count"])
            .rename(columns={"sum": "total_spend", "mean": "avg_price", "count": "bookings"})
            .reset_index()
            .sort_values("month")
        )

    def print_summary(self):
        """Print a formatted analytics report."""
        m = self.summary()
        print("=" * 60)
        print("CORPORATE TRAVEL ANALYTICS")
        print("=" * 60)
        for k, v in m.items():
            if isinstance(v, dict):
                print(f"\n{k}:")
                for kk, vv in v.items():
                    print(f"  {kk}: {vv}%")
            else:
                print(f"{k:<40}: {v}")
        print("=" * 60)
