"""
Phase 14: Flight Comparison Assistant  ⭐⭐⭐⭐⭐

Compare two flights side-by-side:
  - Pros/cons for each
  - Tradeoff analysis
  - Which persona prefers which flight
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


CABIN_MAP = {1: "Economy", 2: "Business", 3: "First", 4: "Premium Economy"}


def _fmt_price(v: Any) -> str:
    try:
        return f"{float(v):,.0f}"
    except Exception:
        return str(v)


def _fmt_dur(v: Any) -> str:
    try:
        mins = int(float(v))
        return f"{mins // 60}h {mins % 60}m"
    except Exception:
        return str(v)


class ComparisonEngine:
    """Produces structured comparisons between any two flights."""

    def compare(
        self, flight_a: pd.Series, flight_b: pd.Series
    ) -> Dict:
        """
        Compare two flight rows.

        Args:
            flight_a, flight_b: pd.Series rows from the features DataFrame.

        Returns:
            Dictionary with keys: summary, flight_a, flight_b, winner_by_dimension.
        """
        dims = self._compare_dimensions(flight_a, flight_b)
        pros_a, cons_a = self._pros_cons(flight_a, flight_b)
        pros_b, cons_b = self._pros_cons(flight_b, flight_a)

        return {
            "summary": self._narrative(flight_a, flight_b, dims),
            "flight_a": {
                "id":         flight_a.get("flight_id"),
                "airline":    flight_a.get("airline"),
                "price":      _fmt_price(flight_a.get("total_price")),
                "duration":   _fmt_dur(flight_a.get("duration_min")),
                "cabin":      CABIN_MAP.get(int(flight_a.get("cabin_class", 1) or 1), "Economy"),
                "stops":      int(flight_a.get("num_stops", 0) or 0),
                "is_direct":  bool(int(flight_a.get("is_direct", 0) or 0)),
                "pros":       pros_a,
                "cons":       cons_a,
            },
            "flight_b": {
                "id":         flight_b.get("flight_id"),
                "airline":    flight_b.get("airline"),
                "price":      _fmt_price(flight_b.get("total_price")),
                "duration":   _fmt_dur(flight_b.get("duration_min")),
                "cabin":      CABIN_MAP.get(int(flight_b.get("cabin_class", 1) or 1), "Economy"),
                "stops":      int(flight_b.get("num_stops", 0) or 0),
                "is_direct":  bool(int(flight_b.get("is_direct", 0) or 0)),
                "pros":       pros_b,
                "cons":       cons_b,
            },
            "winner_by_dimension": dims,
        }

    def _compare_dimensions(
        self, a: pd.Series, b: pd.Series
    ) -> Dict[str, str]:
        """Return which flight wins each dimension ('A', 'B', or 'tie')."""
        dims = {}

        def _cmp(col: str, lower_is_better: bool = True) -> str:
            va = float(a.get(col) or 0)
            vb = float(b.get(col) or 0)
            if va == vb:
                return "tie"
            winner = "A" if (va < vb) == lower_is_better else "B"
            return winner

        dims["price"]    = _cmp("total_price", lower_is_better=True)
        dims["duration"] = _cmp("duration_min", lower_is_better=True)
        dims["cabin"]    = _cmp("cabin_class",  lower_is_better=False)
        dims["stops"]    = _cmp("num_stops",    lower_is_better=True)
        dims["seats"]    = _cmp("seats_available", lower_is_better=False)
        return dims

    def _pros_cons(
        self, this: pd.Series, other: pd.Series
    ) -> Tuple[List[str], List[str]]:
        """Compute pros and cons of `this` relative to `other`."""
        pros: List[str] = []
        cons: List[str] = []

        price_diff = float(this.get("total_price") or 0) - float(other.get("total_price") or 0)
        if price_diff < -50:
            pros.append(f"Cheaper by {abs(price_diff):,.0f}")
        elif price_diff > 50:
            cons.append(f"Costs {price_diff:,.0f} more")

        dur_diff = float(this.get("duration_min") or 0) - float(other.get("duration_min") or 0)
        if dur_diff < -15:
            pros.append(f"Faster by {abs(int(dur_diff))} min")
        elif dur_diff > 15:
            cons.append(f"Slower by {int(dur_diff)} min")

        cabin_a = int(this.get("cabin_class", 1) or 1)
        cabin_b = int(other.get("cabin_class", 1) or 1)
        if cabin_a > cabin_b:
            pros.append(f"Higher cabin: {CABIN_MAP.get(cabin_a)}")
        elif cabin_a < cabin_b:
            cons.append(f"Lower cabin: {CABIN_MAP.get(cabin_a)} vs {CABIN_MAP.get(cabin_b)}")

        if int(this.get("is_direct", 0) or 0) and not int(other.get("is_direct", 0) or 0):
            pros.append("Direct flight")
        elif not int(this.get("is_direct", 0) or 0) and int(other.get("is_direct", 0) or 0):
            cons.append("Has stops (other is direct)")

        if int(this.get("is_morning", 0) or 0) and not int(other.get("is_morning", 0) or 0):
            pros.append("Morning departure")

        if int(this.get("is_major_airline", 0) or 0) and not int(other.get("is_major_airline", 0) or 0):
            pros.append("Major airline")

        return pros, cons

    def _narrative(
        self, a: pd.Series, b: pd.Series, dims: Dict[str, str]
    ) -> str:
        a_wins = sum(1 for v in dims.values() if v == "A")
        b_wins = sum(1 for v in dims.values() if v == "B")
        if a_wins > b_wins:
            return f"Flight A wins {a_wins}/{len(dims)} dimensions. Better overall."
        elif b_wins > a_wins:
            return f"Flight B wins {b_wins}/{len(dims)} dimensions. Better overall."
        else:
            return "Flights are comparable. Choose based on your priorities."

    def why_not(
        self, chosen: pd.Series, not_chosen: pd.Series
    ) -> str:
        """
        Explain why `not_chosen` was not recommended over `chosen`.

        Returns a human-readable 'Why Not?' string.
        """
        _, cons = self._pros_cons(not_chosen, chosen)
        if not cons:
            return "This flight was competitive but the model preferred the recommended option."
        return "Not recommended because: " + "; ".join(f"✗ {c}" for c in cons[:3])
