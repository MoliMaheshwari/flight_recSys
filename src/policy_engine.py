"""
Phase 5: Business Policy Engine  ⭐⭐⭐⭐⭐

Applies corporate travel policies as score adjustments (not hard filters).
Policy violations reduce a flight's score; compliance increases it.

Usage:
    engine = PolicyEngine.from_json('config/policies.json')
    df['policy_score'] = engine.score(df, company_id=57323)
"""

import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class TravelPolicy:
    """Represents a single company's travel policy."""
    company_id: int
    name: str
    max_price: float = np.inf
    allowed_cabin_classes: List[int] = field(default_factory=lambda: [1, 2, 3, 4])
    preferred_airlines: List[str] = field(default_factory=list)
    blocked_airlines: List[str] = field(default_factory=list)
    no_red_eye: bool = False
    max_stops: int = 3
    require_refundable: bool = False
    budget_weight: float = 0.4
    time_weight: float = 0.3
    comfort_weight: float = 0.3


class PolicyEngine:
    """
    Scores flights against corporate travel policies.

    Scoring approach: each policy rule produces a penalty in [0, 1].
    Final policy_score = 1.0 - weighted_penalty (higher = more compliant).
    """

    DEFAULT_POLICY = TravelPolicy(company_id=-1, name="Default")

    def __init__(self, policies: List[TravelPolicy]):
        self._policies: Dict[int, TravelPolicy] = {p.company_id: p for p in policies}

    @classmethod
    def from_json(cls, path: str) -> "PolicyEngine":
        """Load policies from a JSON config file."""
        with open(path) as f:
            data = json.load(f)
        policies = []
        for item in data.get("policies", []):
            policies.append(TravelPolicy(**item))
        return cls(policies)

    def get_policy(self, company_id: int) -> TravelPolicy:
        return self._policies.get(company_id, self.DEFAULT_POLICY)

    def score_row(self, row: pd.Series, policy: TravelPolicy) -> float:
        """
        Compute policy compliance score for a single flight row.

        Returns:
            float in [0, 1] — 1.0 = fully compliant, 0.0 = fully violates.
        """
        penalties: List[float] = []

        # Budget constraint
        price = float(row.get("total_price", 0) or 0)
        if policy.max_price < np.inf and price > 0:
            over = max(0.0, price - policy.max_price) / policy.max_price
            penalties.append(min(over, 1.0) * policy.budget_weight)

        # Cabin class constraint
        cabin = int(row.get("cabin_class", 1) or 1)
        if cabin not in policy.allowed_cabin_classes:
            penalties.append(0.5 * policy.comfort_weight)

        # Preferred airline bonus (negative penalty = bonus — clamp at 0)
        airline = str(row.get("airline", "") or "").upper()
        if policy.preferred_airlines:
            if airline not in policy.preferred_airlines:
                penalties.append(0.1 * policy.time_weight)
            else:
                penalties.append(-0.1)  # bonus

        # Blocked airline
        if airline in policy.blocked_airlines:
            penalties.append(0.8)

        # No red-eye rule
        if policy.no_red_eye:
            is_red_eye = int(row.get("is_red_eye", 0) or 0)
            if is_red_eye:
                penalties.append(0.3 * policy.time_weight)

        # Stops constraint
        stops = int(row.get("num_stops", 0) or 0)
        if stops > policy.max_stops:
            penalties.append(0.2 * policy.time_weight)

        total_penalty = max(0.0, min(sum(penalties), 1.0))
        return round(1.0 - total_penalty, 4)

    def score(self, df: pd.DataFrame, company_id: Optional[int] = None) -> pd.Series:
        """
        Score all rows in df against the company's policy.

        If company_id is None, uses per-row company_id column.

        Returns:
            pd.Series of policy scores (float, 0–1).
        """
        if company_id is not None:
            policy = self.get_policy(company_id)
            return df.apply(lambda row: self.score_row(row, policy), axis=1)

        if "company_id" not in df.columns:
            return pd.Series(1.0, index=df.index)

        scores = []
        for _, row in df.iterrows():
            policy = self.get_policy(int(row.get("company_id", -1) or -1))
            scores.append(self.score_row(row, policy))
        return pd.Series(scores, index=df.index)

    def explain_violations(self, row: pd.Series, company_id: int) -> List[str]:
        """Return human-readable list of policy violations for a flight."""
        policy = self.get_policy(company_id)
        violations = []

        price = float(row.get("total_price", 0) or 0)
        if policy.max_price < np.inf and price > policy.max_price:
            violations.append(f"Over budget: {price:.0f} > {policy.max_price:.0f}")

        cabin = int(row.get("cabin_class", 1) or 1)
        cabin_names = {1: "Economy", 2: "Business", 3: "First", 4: "Premium Economy"}
        if cabin not in policy.allowed_cabin_classes:
            allowed = [cabin_names.get(c, str(c)) for c in policy.allowed_cabin_classes]
            violations.append(f"Cabin not allowed: {cabin_names.get(cabin, str(cabin))} (allowed: {', '.join(allowed)})")

        airline = str(row.get("airline", "") or "").upper()
        if airline in policy.blocked_airlines:
            violations.append(f"Airline blocked: {airline}")

        if policy.no_red_eye and int(row.get("is_red_eye", 0) or 0):
            violations.append("Red-eye flight (not allowed by policy)")

        stops = int(row.get("num_stops", 0) or 0)
        if stops > policy.max_stops:
            violations.append(f"Too many stops: {stops} > {policy.max_stops}")

        return violations
