"""
Phase 12: Explainability Engine  ⭐⭐⭐⭐⭐

Generates human-readable explanations for flight recommendations using SHAP.

Example output:
  "Recommended because: ✓ Cheapest in search, ✓ Preferred airline (SU),
   ✓ Within policy, ✓ Morning departure, ✓ Direct flight"
"""

import numpy as np
import pandas as pd
from typing import Any, Dict, List, Optional, Tuple

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# Human-readable feature descriptions used in explanation text
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "is_cheapest":            "Cheapest in search",
    "is_fastest":             "Fastest in search",
    "is_direct":              "Direct flight",
    "is_morning":             "Morning departure",
    "is_business_or_first":   "Business/First class",
    "is_major_airline":       "Major airline",
    "has_ff":                 "Frequent flyer match",
    "ff_matches_airline":     "Flies with FF airline",
    "has_corp_tariff":        "Corporate tariff applied",
    "low_seats":              "Limited seats (urgency)",
    "has_baggage":            "Includes baggage",
    "price_rank":             "Price rank in search",
    "dur_rank":               "Duration rank in search",
    "cabin_rank":             "Cabin rank in search",
    "price_diff_min":         "Price vs cheapest",
    "dur_diff_min":           "Duration vs fastest",
    "traveler_vip":           "VIP traveler",
    "is_self_booked":         "Self-booked",
    "is_round_trip":          "Round trip",
}


class ExplainabilityEngine:
    """
    Generates SHAP-based and rule-based explanations for flight recommendations.
    """

    def __init__(self, model: Any = None, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names or []
        self._explainer: Any = None

    def fit_shap(self, X_background: np.ndarray):
        """
        Fit the SHAP explainer on a background sample.

        Args:
            X_background: Representative sample of training data (100–500 rows).
        """
        if not SHAP_AVAILABLE:
            print("SHAP not installed. Run: pip install shap")
            return
        if self.model is None:
            raise ValueError("No model set. Pass model= to ExplainabilityEngine().")
        self._explainer = shap.TreeExplainer(self.model)
        print(f"SHAP explainer fitted on {len(X_background)} background samples.")

    def shap_values(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Compute SHAP values for feature matrix X."""
        if self._explainer is None:
            print("Call fit_shap() first.")
            return None
        return self._explainer.shap_values(X)

    def top_shap_features(
        self, X_row: np.ndarray, k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Return top-k features with their SHAP contributions for a single row.

        Args:
            X_row: 1D array of feature values for one flight.
            k: Number of top features to return.

        Returns:
            List of (feature_name, shap_value) sorted by |shap_value| desc.
        """
        if self._explainer is None:
            return []
        shap_vals = self._explainer.shap_values(X_row.reshape(1, -1))[0]
        pairs = list(zip(self.feature_names, shap_vals))
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        return pairs[:k]

    def explain_row(self, row: pd.Series, shap_features: Optional[List[Tuple[str, float]]] = None) -> str:
        """
        Generate human-readable explanation string for one flight.

        Args:
            row: One row from the features DataFrame.
            shap_features: Optional SHAP top features (from top_shap_features()).

        Returns:
            Explanation string.
        """
        reasons: List[str] = []
        caveats: List[str] = []

        # Rule-based positive signals
        if int(row.get("is_cheapest", 0) or 0):
            reasons.append("Cheapest in search")
        if int(row.get("is_fastest", 0) or 0):
            reasons.append("Fastest in search")
        if int(row.get("is_direct", 0) or 0):
            reasons.append("Direct flight")
        if int(row.get("is_morning", 0) or 0):
            reasons.append("Morning departure")
        if int(row.get("is_business_or_first", 0) or 0):
            cabin_map = {2: "Business", 3: "First", 4: "Premium Economy"}
            cabin_name = cabin_map.get(int(row.get("cabin_int", 2) or 2), "Premium")
            reasons.append(f"{cabin_name} class")
        if int(row.get("is_major_airline", 0) or 0):
            reasons.append(f"Major airline ({row.get('airline', '')})")
        if int(row.get("ff_matches_airline", 0) or 0):
            reasons.append("Earns frequent flyer miles")
        if int(row.get("has_corp_tariff", 0) or 0):
            reasons.append("Corporate tariff applied")
        if int(row.get("has_baggage", 0) or 0):
            reasons.append("Baggage included")

        # Numeric context
        price_rank = row.get("price_rank")
        if price_rank is not None and price_rank <= 3 and not int(row.get("is_cheapest", 0) or 0):
            reasons.append(f"#{int(price_rank)} cheapest in search")

        dur_rank = row.get("dur_rank")
        if dur_rank is not None and dur_rank <= 3 and not int(row.get("is_fastest", 0) or 0):
            reasons.append(f"#{int(dur_rank)} fastest in search")

        # SHAP-based reasons (if available)
        if shap_features:
            for feat, val in shap_features:
                if val > 0 and feat in FEATURE_DESCRIPTIONS:
                    desc = FEATURE_DESCRIPTIONS[feat]
                    if desc not in reasons:
                        reasons.append(desc)

        # Caveats
        price_diff = row.get("price_diff_min")
        if price_diff is not None and float(price_diff or 0) > 1000:
            caveats.append(f"{float(price_diff):.0f} more than cheapest")

        stops = int(row.get("num_stops", 0) or 0)
        if stops > 1:
            caveats.append(f"{stops} stops")

        # Build output
        if not reasons:
            reasons.append("Ranked by model score")

        explanation = "Recommended because: " + ", ".join(f"✓ {r}" for r in reasons[:5])
        if caveats:
            explanation += " | Note: " + "; ".join(caveats)
        return explanation

    def global_feature_importance(self, X: np.ndarray, top_n: int = 20) -> pd.DataFrame:
        """
        Compute global mean |SHAP| importance.

        Returns:
            DataFrame with columns ['feature', 'mean_abs_shap'] sorted desc.
        """
        if not SHAP_AVAILABLE or self._explainer is None:
            if self.model is not None and hasattr(self.model, "feature_importances_"):
                imp = self.model.feature_importances_
                return pd.DataFrame({
                    "feature": self.feature_names,
                    "importance": imp,
                }).sort_values("importance", ascending=False).head(top_n)
            return pd.DataFrame(columns=["feature", "importance"])

        shap_vals = self._explainer.shap_values(X)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        df = pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": mean_abs})
        return df.sort_values("mean_abs_shap", ascending=False).head(top_n)
