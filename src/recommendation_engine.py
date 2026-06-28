"""
Phase 13: Central Recommendation Engine

Orchestrates all scoring components into a single pipeline:
  ML Score × Policy Score × Persona Score → Final Ranked Recommendations

Each search session returns 5 categorised recommendations:
  Best Overall, Best Value, Fastest, Most Flexible, Best Corporate Choice
"""

import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.preprocessing import preprocess_flights
from src.feature_engineering import FlightFeatureEngineer
from src.policy_engine import PolicyEngine
from src.personas import PersonaEngine
from src.tradeoff_engine import TradeoffEngine
from src.explainability import ExplainabilityEngine
from src.comparison_engine import ComparisonEngine


CABIN_MAP = {1: "Economy", 2: "Business", 3: "First", 4: "Premium Economy"}


class RecommendationEngine:
    """
    Central orchestrator for the FlightRank recommendation pipeline.

    Pipeline:
        raw_df → preprocess → feature_engineer → ML_score
                            → policy_score
                            → persona_score
                            → tradeoff_rerank
                            → categorise → explain → return
    """

    def __init__(
        self,
        model_path: str = "models/best_ranker.pkl",
        policies_path: str = "config/policies.json",
        personas_path: str = "config/personas.json",
        tradeoffs_path: str = "config/tradeoffs.json",
    ):
        self.model: Any = None
        self.feature_engineer = FlightFeatureEngineer()
        self.policy_engine: Optional[PolicyEngine] = None
        self.persona_engine = PersonaEngine()
        self.tradeoff_engine: Optional[TradeoffEngine] = None
        self.explainer = ExplainabilityEngine()
        self.comparator = ComparisonEngine()

        self._load_components(model_path, policies_path, personas_path, tradeoffs_path)

    def _load_components(self, model_path, policies_path, personas_path, tradeoffs_path):
        if Path(model_path).exists():
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            print(f"Loaded model from {model_path}")
        else:
            print(f"[WARNING] No model found at {model_path}. Scores will be price-based.")

        if Path(policies_path).exists():
            self.policy_engine = PolicyEngine.from_json(policies_path)
        else:
            print(f"[WARNING] No policies config at {policies_path}.")

        if Path(tradeoffs_path).exists():
            with open(tradeoffs_path) as f:
                self.tradeoff_engine = TradeoffEngine(json.load(f).get("tradeoffs", {}))
        else:
            self.tradeoff_engine = TradeoffEngine({})

    def recommend(
        self,
        session_df: pd.DataFrame,
        persona_id: str = "consultant",
        company_id: Optional[int] = None,
        top_k: int = 5,
        cost_vs_convenience: float = 0.5,
        time_vs_price: float = 0.5,
        policy_vs_flexibility: float = 0.5,
    ) -> Dict:
        """
        Generate ranked recommendations for a single search session.

        Args:
            session_df: All flight options for one ranker_id (pre-processed or raw).
            persona_id: Traveler persona ('executive', 'consultant', 'sales', 'engineer').
            company_id: Company ID for policy lookup.
            top_k: Number of recommendations to return.
            cost_vs_convenience: Tradeoff slider (0–1).
            time_vs_price: Tradeoff slider (0–1).
            policy_vs_flexibility: Tradeoff slider (0–1).

        Returns:
            Dict with 'recommendations', 'categories', 'session_stats'.
        """
        df = session_df.copy()

        # ── Feature engineering ────────────────────────────────────────────
        if "dep_hour" not in df.columns:
            df = self.feature_engineer.engineer_features(df)

        # ── ML Score ──────────────────────────────────────────────────────
        if self.model is not None and hasattr(self.model, "predict"):
            feat_cols = self.feature_engineer.get_feature_columns(df)
            X = df[feat_cols].fillna(0).values.astype(np.float32)
            raw_scores = self.model.predict(X).astype(float)
        else:
            # Fallback: inverse price rank
            raw_scores = (1 / df["total_price"].rank()).values

        ml_scores = pd.Series(raw_scores, index=df.index)

        # ── Policy Score ──────────────────────────────────────────────────
        if self.policy_engine is not None:
            cid = company_id if company_id is not None else int(df["company_id"].iloc[0]) if "company_id" in df.columns else -1
            policy_scores = self.policy_engine.score(df, company_id=cid)
        else:
            policy_scores = pd.Series(1.0, index=df.index)

        # ── Persona Score ─────────────────────────────────────────────────
        persona_scores = self.persona_engine.score(df, persona_id)

        # ── Tradeoff Composite Score ──────────────────────────────────────
        df["ml_score"]      = ml_scores
        df["policy_score"]  = policy_scores
        df["persona_score"] = persona_scores

        reranked = self.tradeoff_engine.rerank(
            df,
            cost_vs_convenience=cost_vs_convenience,
            time_vs_price=time_vs_price,
            policy_vs_flexibility=policy_vs_flexibility,
            ml_scores=ml_scores,
            policy_scores=policy_scores,
            persona_scores=persona_scores,
        )

        top = reranked.sort_values("tradeoff_rank").head(top_k)

        # ── Build output ──────────────────────────────────────────────────
        recommendations = []
        for _, row in top.iterrows():
            explanation = self.explainer.explain_row(row)
            rec = {
                "rank":           int(row.get("tradeoff_rank", 0)),
                "flight_id":      row.get("flight_id"),
                "airline":        row.get("airline"),
                "price":          float(row.get("total_price", 0) or 0),
                "duration_min":   float(row.get("duration_min", 0) or 0),
                "cabin":          CABIN_MAP.get(int(row.get("cabin_class", 1) or 1), "Economy"),
                "stops":          int(row.get("num_stops", 0) or 0),
                "origin":         row.get("origin"),
                "destination":    row.get("destination"),
                "ml_score":       round(float(row.get("ml_score", 0) or 0), 4),
                "policy_score":   round(float(row.get("policy_score", 0) or 0), 4),
                "persona_score":  round(float(row.get("persona_score", 0) or 0), 4),
                "tradeoff_score": round(float(row.get("tradeoff_score", 0) or 0), 4),
                "explanation":    explanation,
            }
            recommendations.append(rec)

        categories = self._categorise(reranked)
        session_stats = self._session_stats(df)

        return {
            "recommendations": recommendations,
            "categories":      categories,
            "session_stats":   session_stats,
            "persona":         persona_id,
        }

    def _categorise(self, df: pd.DataFrame) -> Dict[str, Optional[int]]:
        """Return flight_id for each named category."""
        def _get(mask: pd.Series) -> Optional[Any]:
            sub = df[mask]
            return int(sub.iloc[0]["flight_id"]) if len(sub) else None

        cats = {}
        if "total_price" in df.columns:
            cheapest_idx = df["total_price"].idxmin()
            cats["Best Value"] = int(df.loc[cheapest_idx, "flight_id"])
        if "duration_min" in df.columns:
            fastest_idx = df["duration_min"].idxmin()
            cats["Fastest"] = int(df.loc[fastest_idx, "flight_id"])
        if "tradeoff_rank" in df.columns:
            best_idx = df["tradeoff_rank"].idxmin()
            cats["Best Overall"] = int(df.loc[best_idx, "flight_id"])
        if "is_direct" in df.columns:
            cats["Most Direct"] = _get(df["is_direct"] == 1)
        if "policy_score" in df.columns:
            top_policy_idx = df["policy_score"].idxmax()
            cats["Best Corporate Choice"] = int(df.loc[top_policy_idx, "flight_id"])
        return cats

    def _session_stats(self, df: pd.DataFrame) -> Dict:
        stats = {"total_options": len(df)}
        if "total_price" in df.columns:
            stats["price_range"] = {
                "min": round(float(df["total_price"].min()), 2),
                "max": round(float(df["total_price"].max()), 2),
                "mean": round(float(df["total_price"].mean()), 2),
            }
        if "duration_min" in df.columns:
            stats["duration_range_min"] = {
                "min": int(df["duration_min"].min()),
                "max": int(df["duration_min"].max()),
            }
        return stats
