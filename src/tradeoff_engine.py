"""
Phase 13: Trade-off Explorer  ⭐⭐⭐⭐⭐

Interactive sliders that re-rank flights dynamically:
  - Cost ↔ Convenience
  - Policy ↔ Flexibility
  - Time  ↔ Price

Usage:
    engine = TradeoffEngine.from_json('config/tradeoffs.json')
    df['tradeoff_score'] = engine.score(df, cost_vs_convenience=0.3, time_vs_price=0.7)
"""

import json
import numpy as np
import pandas as pd
from typing import Optional


class TradeoffEngine:
    """
    Reranks flights based on continuous user-defined preference sliders.

    Each slider is a float in [0, 1]:
      cost_vs_convenience: 0=minimize cost, 1=maximize convenience
      policy_vs_flexibility: 0=strict policy, 1=ignore policy
      time_vs_price: 0=minimize price, 1=minimize travel time
    """

    def __init__(self, config: dict):
        self._config = config
        self._final_weights = config.get("final_score_weights", {
            "ml_score": 0.50,
            "policy_score": 0.25,
            "persona_score": 0.25,
        })

    @classmethod
    def from_json(cls, path: str) -> "TradeoffEngine":
        with open(path) as f:
            data = json.load(f)
        return cls(data.get("tradeoffs", {}))

    def _interp(self, slider: float, at_0: float, at_1: float) -> float:
        """Linearly interpolate weight between slider=0 and slider=1."""
        slider = float(np.clip(slider, 0, 1))
        return at_0 + slider * (at_1 - at_0)

    def score(
        self,
        df: pd.DataFrame,
        cost_vs_convenience: float = 0.5,
        time_vs_price: float = 0.5,
        policy_vs_flexibility: float = 0.5,
        ml_scores: Optional[pd.Series] = None,
        policy_scores: Optional[pd.Series] = None,
        persona_scores: Optional[pd.Series] = None,
    ) -> pd.Series:
        """
        Compute composite tradeoff score for each flight.

        Args:
            df: Feature DataFrame.
            cost_vs_convenience: 0=cheapest, 1=most convenient.
            time_vs_price: 0=cheapest, 1=fastest.
            policy_vs_flexibility: 0=strict policy, 1=ignore policy.
            ml_scores: Optional pre-computed ML model scores.
            policy_scores: Optional pre-computed policy scores.
            persona_scores: Optional pre-computed persona scores.

        Returns:
            pd.Series of composite scores (0–1).
        """
        n = len(df)

        def _norm_group(series: pd.Series, ascending: bool = True) -> pd.Series:
            """Group-wise min-max normalisation."""
            if "ranker_id" in df.columns:
                mn = df.groupby("ranker_id")[series.name].transform("min")
                mx = df.groupby("ranker_id")[series.name].transform("max")
            else:
                mn, mx = series.min(), series.max()
            rng = (mx - mn).replace(0, 1)
            normed = (series - mn) / rng
            return (1 - normed) if ascending else normed

        score = pd.Series(0.0, index=df.index)

        # ── Price component ────────────────────────────────────────────────
        if "total_price" in df.columns:
            price_w = self._interp(cost_vs_convenience, 0.7, 0.1) * \
                      self._interp(time_vs_price, 0.8, 0.1)
            s = df["total_price"].copy()
            s.name = "total_price"
            score += price_w * _norm_group(s, ascending=True)

        # ── Duration component ─────────────────────────────────────────────
        if "duration_min" in df.columns:
            dur_w = self._interp(time_vs_price, 0.1, 0.7)
            s = df["duration_min"].copy()
            s.name = "duration_min"
            score += dur_w * _norm_group(s, ascending=True)

        # ── Convenience component (cabin + direct + morning) ───────────────
        if "cabin_int" in df.columns:
            conv_w = self._interp(cost_vs_convenience, 0.0, 0.4)
            cabin_norm = ((df["cabin_int"].fillna(1) - 1) / 3).clip(0, 1)
            score += conv_w * cabin_norm

        if "is_direct" in df.columns:
            conv_w2 = self._interp(cost_vs_convenience, 0.0, 0.2)
            score += conv_w2 * df["is_direct"].fillna(0)

        # ── Policy component ───────────────────────────────────────────────
        policy_w = self._interp(policy_vs_flexibility, 0.3, 0.0)
        if policy_scores is not None:
            score += policy_w * policy_scores.fillna(0.5)

        # ── ML score component ─────────────────────────────────────────────
        if ml_scores is not None:
            ml_w = float(self._final_weights.get("ml_score", 0.5))
            # Normalize ML scores within session
            ml = ml_scores.copy()
            ml.name = "_ml"
            if "ranker_id" in df.columns:
                df_tmp = df.assign(_ml=ml)
                mn = df_tmp.groupby("ranker_id")["_ml"].transform("min")
                mx = df_tmp.groupby("ranker_id")["_ml"].transform("max")
            else:
                mn, mx = ml.min(), ml.max()
            ml_norm = (ml - mn) / (mx - mn + 1e-9)
            score += ml_w * ml_norm.fillna(0)

        # ── Persona score component ────────────────────────────────────────
        if persona_scores is not None:
            persona_w = float(self._final_weights.get("persona_score", 0.25))
            score += persona_w * persona_scores.fillna(0.5)

        return score.clip(0, 1).round(4)

    def rerank(
        self,
        df: pd.DataFrame,
        cost_vs_convenience: float = 0.5,
        time_vs_price: float = 0.5,
        policy_vs_flexibility: float = 0.5,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Add tradeoff_score and tradeoff_rank columns to df.
        Sorted by ranker_id then tradeoff_rank.
        """
        out = df.copy()
        out["tradeoff_score"] = self.score(
            df, cost_vs_convenience, time_vs_price, policy_vs_flexibility, **kwargs
        )
        if "ranker_id" in df.columns:
            out["tradeoff_rank"] = out.groupby("ranker_id")["tradeoff_score"].rank(
                method="min", ascending=False
            )
        else:
            out["tradeoff_rank"] = out["tradeoff_score"].rank(method="min", ascending=False)
        return out.sort_values(["ranker_id", "tradeoff_rank"] if "ranker_id" in df.columns else "tradeoff_rank")
