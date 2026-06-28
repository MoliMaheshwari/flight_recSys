"""
Phase 6: Traveler Personas  ⭐⭐⭐⭐⭐

Defines 4 corporate traveler archetypes with different preference weights.
Same flights → different rankings per persona.

Personas:
  - Executive:   Shortest time, refundable, preferred airline, business class
  - Consultant:  Morning departure, flexible, few layovers, mid-price
  - Sales:       Cheapest, same-day return, quick turnaround
  - Engineer:    Balanced cost/convenience, direct flights preferred
"""

import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class PersonaWeights:
    """Score weights for each preference dimension (must sum to ~1.0)."""
    price:       float = 0.25   # lower price = better
    duration:    float = 0.25   # shorter = better
    cabin:       float = 0.20   # higher class = better
    morning:     float = 0.10   # morning departure preferred
    direct:      float = 0.10   # direct flight preferred
    refundable:  float = 0.05   # refundable preferred
    airline:     float = 0.05   # preferred airline match


@dataclass
class Persona:
    """A named traveler archetype with preference weights."""
    id: str
    name: str
    description: str
    weights: PersonaWeights
    preferred_airlines: List[str] = field(default_factory=list)
    preferred_cabin: int = 1   # 1=Economy, 2=Business, 3=First


# ── Default persona definitions ───────────────────────────────────────────────

PERSONAS: Dict[str, Persona] = {
    "executive": Persona(
        id="executive",
        name="Executive",
        description="Shortest time, refundable, preferred airline, business class",
        preferred_cabin=2,
        preferred_airlines=["SU", "S7", "LH", "BA", "EK"],
        weights=PersonaWeights(
            price=0.05,
            duration=0.35,
            cabin=0.30,
            morning=0.05,
            direct=0.10,
            refundable=0.10,
            airline=0.05,
        ),
    ),
    "consultant": Persona(
        id="consultant",
        name="Consultant",
        description="Morning departure, flexible, few layovers, mid-price",
        preferred_cabin=1,
        preferred_airlines=["S7", "SU"],
        weights=PersonaWeights(
            price=0.20,
            duration=0.20,
            cabin=0.10,
            morning=0.25,
            direct=0.15,
            refundable=0.05,
            airline=0.05,
        ),
    ),
    "sales": Persona(
        id="sales",
        name="Sales",
        description="Cheapest, same-day return, quick turnaround",
        preferred_cabin=1,
        preferred_airlines=[],
        weights=PersonaWeights(
            price=0.50,
            duration=0.20,
            cabin=0.00,
            morning=0.10,
            direct=0.15,
            refundable=0.00,
            airline=0.05,
        ),
    ),
    "engineer": Persona(
        id="engineer",
        name="Engineer",
        description="Balanced cost/convenience, direct flights preferred",
        preferred_cabin=1,
        preferred_airlines=[],
        weights=PersonaWeights(
            price=0.30,
            duration=0.25,
            cabin=0.05,
            morning=0.05,
            direct=0.25,
            refundable=0.05,
            airline=0.05,
        ),
    ),
}


class PersonaEngine:
    """
    Scores flights for a given traveler persona.

    All component scores are normalized to [0, 1] within the search session
    (group-wise) so rankings are relative, not absolute.
    """

    def __init__(self, personas: Optional[Dict[str, Persona]] = None):
        self._personas = personas or PERSONAS

    @classmethod
    def from_json(cls, path: str) -> "PersonaEngine":
        with open(path) as f:
            data = json.load(f)
        personas: Dict[str, Persona] = {}
        for item in data.get("personas", []):
            w = PersonaWeights(**item.pop("weights"))
            personas[item["id"]] = Persona(weights=w, **item)
        return cls(personas)

    def get_persona(self, persona_id: str) -> Persona:
        return self._personas.get(persona_id, PERSONAS["consultant"])

    def score(self, df: pd.DataFrame, persona_id: str) -> pd.Series:
        """
        Compute persona-specific score for each flight row.

        Scores are session-normalised so within a ranker_id the best flight
        scores 1.0 and the worst 0.0.

        Args:
            df: DataFrame with flight features (must include ranker_id).
            persona_id: One of 'executive', 'consultant', 'sales', 'engineer'.

        Returns:
            pd.Series of persona scores (float, 0–1).
        """
        persona = self.get_persona(persona_id)
        w = persona.weights

        scores = pd.Series(0.0, index=df.index)

        def _norm(series: pd.Series, ascending: bool = True) -> pd.Series:
            """Min-max normalise within session; ascending=True → lower=better."""
            if "ranker_id" in df.columns:
                mn = df.groupby("ranker_id")[series.name].transform("min")
                mx = df.groupby("ranker_id")[series.name].transform("max")
            else:
                mn, mx = series.min(), series.max()
            rng = (mx - mn).replace(0, 1)
            normed = (series - mn) / rng
            return (1 - normed) if ascending else normed

        # Price score (lower price = better)
        if "total_price" in df.columns and w.price > 0:
            s = _norm(df["total_price"], ascending=True)
            scores += w.price * s

        # Duration score (shorter = better)
        if "duration_min" in df.columns and w.duration > 0:
            s = _norm(df["duration_min"], ascending=True)
            scores += w.duration * s

        # Cabin score (higher cabin class = better for executive)
        if "cabin_class" in df.columns and w.cabin > 0:
            cabin_normed = ((df["cabin_class"].fillna(1) - 1) / 3).clip(0, 1)
            scores += w.cabin * cabin_normed

        # Morning departure score
        if "is_morning" in df.columns and w.morning > 0:
            scores += w.morning * df["is_morning"].fillna(0)

        # Direct flight score
        if "is_direct" in df.columns and w.direct > 0:
            scores += w.direct * df["is_direct"].fillna(0)

        # Preferred airline match
        if "airline" in df.columns and persona.preferred_airlines and w.airline > 0:
            match = df["airline"].isin(persona.preferred_airlines).astype(float)
            scores += w.airline * match

        return scores.clip(0, 1).round(4)

    def rank_flights(self, df: pd.DataFrame, persona_id: str) -> pd.DataFrame:
        """
        Add persona_score and persona_rank columns to df.

        Returns:
            df with 'persona_score' and 'persona_rank' columns added.
        """
        out = df.copy()
        out["persona_score"] = self.score(df, persona_id)
        if "ranker_id" in df.columns:
            out["persona_rank"] = out.groupby("ranker_id")["persona_score"].rank(
                method="min", ascending=False
            )
        else:
            out["persona_rank"] = out["persona_score"].rank(method="min", ascending=False)
        return out

    def explain(self, row: pd.Series, persona_id: str) -> List[str]:
        """Return human-readable score drivers for this persona."""
        persona = self.get_persona(persona_id)
        w = persona.weights
        drivers: List[str] = []

        if w.price > 0.3:
            drivers.append("Lowest cost prioritised")
        if w.duration > 0.3:
            drivers.append("Shortest travel time prioritised")
        if w.cabin > 0.2 and int(row.get("cabin_class", 1) or 1) >= 2:
            drivers.append("Business/First class preferred")
        if w.morning > 0.2 and int(row.get("is_morning", 0) or 0):
            drivers.append("Morning departure preferred")
        if w.direct > 0.2 and int(row.get("is_direct", 0) or 0):
            drivers.append("Direct flight preferred")
        if persona.preferred_airlines and str(row.get("airline", "") or "").upper() in persona.preferred_airlines:
            drivers.append(f"Preferred airline ({row.get('airline')})")

        return drivers or ["No strong preference matched"]
