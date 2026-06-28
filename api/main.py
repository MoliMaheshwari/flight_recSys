"""
Phase 16: Recommendation API  ⭐⭐⭐⭐⭐

FastAPI service for FlightRank.

Endpoints:
  POST /recommend        — Rank flights for a search session
  POST /compare          — Compare two flights side-by-side
  POST /explain          — Explain why a flight was recommended
  POST /simulate_policy  — Test different corporate policy settings
  GET  /analytics        — Travel analytics from stored selections
  GET  /health           — Health check

Run:
    uvicorn api.main:app --reload --port 8000
"""

import sys
import os
from pathlib import Path

# Allow imports from project root
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Any, Dict, List, Optional

from api.schemas import (
    RecommendRequest, RecommendResponse,
    CompareRequest, CompareResponse,
    ExplainRequest, ExplainResponse,
    PolicySimulateRequest, PolicySimulateResponse,
    AnalyticsResponse, HealthResponse,
    AdvisorRequest, AdvisorResponse,
    FlightInput,
)
from src.policy_engine import PolicyEngine, TravelPolicy
from src.personas import PersonaEngine
from src.tradeoff_engine import TradeoffEngine
from src.comparison_engine import ComparisonEngine
from src.explainability import ExplainabilityEngine
from src.analytics import TravelAnalytics
from src.llm_advisor import LLMAdvisor

# ── App setup ───────────────────────────────────────────────────────────────────

app = FastAPI(
    title="FlightRank API",
    description="Enterprise Travel Recommendation Platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Component loading ────────────────────────────────────────────────────────────

_model = None
_policy_engine: Optional[PolicyEngine] = None
_persona_engine = PersonaEngine()
_tradeoff_engine: Optional[TradeoffEngine] = None
_comparator = ComparisonEngine()
_explainer = ExplainabilityEngine()


@app.on_event("startup")
def load_components():
    global _model, _policy_engine, _tradeoff_engine
    import json, pickle

    model_path = ROOT / "models" / "best_ranker.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            _model = pickle.load(f)
        print(f"Loaded model from {model_path}")
    else:
        print("[WARNING] No model found — using price-based ranking fallback.")

    policies_path = ROOT / "config" / "policies.json"
    if policies_path.exists():
        _policy_engine = PolicyEngine.from_json(str(policies_path))
        print("Loaded policy engine.")

    tradeoffs_path = ROOT / "config" / "tradeoffs.json"
    if tradeoffs_path.exists():
        with open(tradeoffs_path) as f:
            cfg = json.load(f)
        _tradeoff_engine = TradeoffEngine(cfg.get("tradeoffs", {}))
        print("Loaded tradeoff engine.")


# ── Helper ───────────────────────────────────────────────────────────────────────

def _flights_to_df(flights: List[FlightInput]) -> pd.DataFrame:
    return pd.DataFrame([f.model_dump() for f in flights])


def _ml_score(df: pd.DataFrame) -> pd.Series:
    """Compute ML or fallback scores."""
    if _model is not None and hasattr(_model, "predict"):
        from src.feature_engineering import FlightFeatureEngineer
        eng = FlightFeatureEngineer()
        featured = eng.engineer_features(df)
        feat_cols = eng.get_feature_columns(featured)
        X = featured[feat_cols].fillna(0).values.astype(np.float32)
        return pd.Series(_model.predict(X).astype(float), index=df.index)
    # Fallback: inverse price rank
    return pd.Series(
        1 / df["total_price"].rank(method="min").values, index=df.index
    )


# ── Endpoints ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        policies_loaded=_policy_engine is not None,
    )


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    if not req.flights:
        raise HTTPException(status_code=400, detail="No flights provided.")

    df = _flights_to_df(req.flights)

    ml_scores     = _ml_score(df)
    policy_scores = (
        _policy_engine.score(df, company_id=req.company_id)
        if _policy_engine else pd.Series(1.0, index=df.index)
    )
    persona_scores = _persona_engine.score(df, req.persona_id)

    te = _tradeoff_engine or TradeoffEngine({})
    reranked = te.rerank(
        df,
        cost_vs_convenience=req.cost_vs_convenience,
        time_vs_price=req.time_vs_price,
        policy_vs_flexibility=req.policy_vs_flexibility,
        ml_scores=ml_scores,
        policy_scores=policy_scores,
        persona_scores=persona_scores,
    )
    reranked["ml_score"]      = ml_scores.values
    reranked["policy_score"]  = policy_scores.values
    reranked["persona_score"] = persona_scores.values

    top = reranked.sort_values("tradeoff_rank").head(req.top_k)

    recommendations = []
    for _, row in top.iterrows():
        cabin_map = {1: "Economy", 2: "Business", 3: "First", 4: "Premium Economy"}
        rec = {
            "rank":           int(row.get("tradeoff_rank", 0)),
            "flight_id":      row.get("flight_id"),
            "airline":        row.get("airline", ""),
            "price":          float(row.get("total_price", 0) or 0),
            "duration_min":   float(row.get("duration_min", 0) or 0),
            "cabin":          cabin_map.get(int(row.get("cabin_class", 1) or 1), "Economy"),
            "stops":          int(row.get("num_stops", 0) or 0),
            "origin":         row.get("origin", ""),
            "destination":    row.get("destination", ""),
            "ml_score":       round(float(row.get("ml_score", 0) or 0), 4),
            "policy_score":   round(float(row.get("policy_score", 0) or 0), 4),
            "persona_score":  round(float(row.get("persona_score", 0) or 0), 4),
            "tradeoff_score": round(float(row.get("tradeoff_score", 0) or 0), 4),
            "explanation":    _explainer.explain_row(row),
        }
        recommendations.append(rec)

    # Categories
    categories: Dict[str, Any] = {}
    if "total_price" in reranked.columns:
        categories["Best Value"] = int(reranked.loc[reranked["total_price"].idxmin(), "flight_id"] or 0)
    if "duration_min" in reranked.columns:
        categories["Fastest"] = int(reranked.loc[reranked["duration_min"].idxmin(), "flight_id"] or 0)
    if "tradeoff_rank" in reranked.columns:
        categories["Best Overall"] = int(reranked.loc[reranked["tradeoff_rank"].idxmin(), "flight_id"] or 0)

    session_stats = {
        "total_options": len(df),
        "price_range": {
            "min": round(float(df["total_price"].min()), 2),
            "max": round(float(df["total_price"].max()), 2),
        },
    }

    return RecommendResponse(
        recommendations=recommendations,
        categories=categories,
        session_stats=session_stats,
        persona=req.persona_id,
    )


@app.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest):
    a = pd.Series(req.flight_a.model_dump())
    b = pd.Series(req.flight_b.model_dump())
    result = _comparator.compare(a, b)
    return CompareResponse(**result)


@app.post("/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest):
    row = pd.Series(req.flight.model_dump())
    explanation = _explainer.explain_row(row)
    persona_drivers = _persona_engine.get_persona(req.persona_id).weights.__dict__
    top_features = [
        {"feature": k, "weight": v}
        for k, v in sorted(persona_drivers.items(), key=lambda x: -x[1])
    ]
    return ExplainResponse(
        explanation=explanation,
        top_features=top_features,
        persona_drivers=_persona_engine.explain(row, req.persona_id),
    )


@app.post("/simulate_policy", response_model=PolicySimulateResponse)
def simulate_policy(req: PolicySimulateRequest):
    df = _flights_to_df(req.flights)
    policy = TravelPolicy(
        company_id=-999,
        name="Simulated",
        max_price=req.max_price,
        allowed_cabin_classes=req.allowed_cabin_classes,
        preferred_airlines=req.preferred_airlines,
        blocked_airlines=req.blocked_airlines,
        no_red_eye=req.no_red_eye,
        max_stops=req.max_stops,
    )
    temp_engine = PolicyEngine([policy])
    scores = temp_engine.score(df, company_id=-999)

    results = []
    violations_summary: Dict[str, int] = {}
    compliant = 0
    non_compliant = 0

    for i, (_, row) in enumerate(df.iterrows()):
        score = float(scores.iloc[i])
        viols = temp_engine.explain_violations(row, -999)
        if viols:
            non_compliant += 1
            for v in viols:
                key = v.split(":")[0]
                violations_summary[key] = violations_summary.get(key, 0) + 1
        else:
            compliant += 1
        results.append({
            "flight_id": row.get("flight_id"),
            "policy_score": round(score, 4),
            "violations": viols,
            "compliant": len(viols) == 0,
        })

    return PolicySimulateResponse(
        scored_flights=results,
        compliant_count=compliant,
        non_compliant_count=non_compliant,
        violations_summary=violations_summary,
    )


@app.get("/analytics", response_model=AnalyticsResponse)
def analytics():
    """
    Return corporate travel analytics from processed selection data.

    Reads data/processed/flights_eda.parquet (produced by the EDA notebook).
    """
    data_path = ROOT / "data" / "processed" / "flights_eda.parquet"
    if not data_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No processed data found. Run notebooks/01_EDA.ipynb to generate it.",
        )

    df = pd.read_parquet(data_path)
    analytics_engine = TravelAnalytics(df)

    def _records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
        return frame.to_dict(orient="records") if not frame.empty else []

    return AnalyticsResponse(
        metrics=analytics_engine.summary(),
        top_airlines=_records(analytics_engine.top_airlines()),
        top_routes=_records(analytics_engine.top_routes()),
        selection_by_rank=_records(analytics_engine.selection_by_price_rank()),
    )


@app.post("/advisor", response_model=AdvisorResponse)
def advisor(req: AdvisorRequest):
    """Generate a natural-language recommendation summary via local LLM (Ollama)."""
    if not req.flights:
        raise HTTPException(status_code=400, detail="No flights provided.")

    # Reuse the recommend pipeline to get ranked flights
    rec_resp = recommend(RecommendRequest(
        flights=req.flights,
        persona_id=req.persona_id,
        company_id=req.company_id,
        top_k=5,
    ))

    recs = [r.model_dump() if hasattr(r, "model_dump") else r for r in rec_resp.recommendations]
    if not recs:
        raise HTTPException(status_code=500, detail="No recommendations generated.")

    top = recs[0]
    alternatives = recs[1:]

    advisor_engine = LLMAdvisor(use_llm=req.use_llm)
    summary = advisor_engine.recommend_summary(
        top_flight=top,
        alternatives=alternatives,
        persona_id=req.persona_id,
        policy_score=top.get("policy_score", 1.0),
    )

    return AdvisorResponse(
        summary=summary,
        top_flight_id=top.get("flight_id"),
        persona=req.persona_id,
    )
