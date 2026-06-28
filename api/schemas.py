"""
Phase 16: API Request/Response Schemas

Pydantic models for all FastAPI endpoints.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Request models ──────────────────────────────────────────────────────────────

class FlightInput(BaseModel):
    ranker_id: int
    flight_id: Optional[int] = None
    total_price: float
    taxes: float = 0.0
    duration_min: float = 0.0
    cabin_class: int = 1
    num_stops: int = 0
    airline: str = ""
    origin: str = ""
    destination: str = ""
    is_vip: bool = False
    frequent_flyer: str = "NONE"
    nationality: int = -1
    company_id: int = -1
    corporate_tariff: int = -1
    sex: bool = False
    by_self: bool = False
    is_round_trip: int = 0
    seats_available: float = 0.0
    baggage_quantity: float = 0.0
    dep_hour: int = -1
    is_morning: int = 0
    is_direct: int = 0
    is_major_airline: int = 0
    is_red_eye: int = 0


class RecommendRequest(BaseModel):
    flights: List[FlightInput] = Field(..., description="All flight options for one search session")
    persona_id: str = Field("consultant", description="Traveler persona: executive/consultant/sales/engineer")
    company_id: Optional[int] = Field(None, description="Company ID for policy lookup")
    top_k: int = Field(5, ge=1, le=20)
    cost_vs_convenience: float = Field(0.5, ge=0.0, le=1.0)
    time_vs_price: float = Field(0.5, ge=0.0, le=1.0)
    policy_vs_flexibility: float = Field(0.5, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    flight_a: FlightInput
    flight_b: FlightInput


class ExplainRequest(BaseModel):
    flight: FlightInput
    persona_id: str = "consultant"


class PolicySimulateRequest(BaseModel):
    flights: List[FlightInput]
    max_price: float = Field(20000.0)
    allowed_cabin_classes: List[int] = Field(default=[1, 2])
    no_red_eye: bool = False
    max_stops: int = 3
    preferred_airlines: List[str] = Field(default=[])
    blocked_airlines: List[str] = Field(default=[])


# ── Response models ─────────────────────────────────────────────────────────────

class RecommendedFlight(BaseModel):
    rank: int
    flight_id: Optional[int]
    airline: Optional[str]
    price: float
    duration_min: float
    cabin: str
    stops: int
    origin: Optional[str]
    destination: Optional[str]
    ml_score: float
    policy_score: float
    persona_score: float
    tradeoff_score: float
    explanation: str


class RecommendResponse(BaseModel):
    recommendations: List[RecommendedFlight]
    categories: Dict[str, Optional[int]]
    session_stats: Dict[str, Any]
    persona: str


class FlightDetail(BaseModel):
    id: Optional[int]
    airline: Optional[str]
    price: str
    duration: str
    cabin: str
    stops: int
    is_direct: bool
    pros: List[str]
    cons: List[str]


class CompareResponse(BaseModel):
    summary: str
    flight_a: FlightDetail
    flight_b: FlightDetail
    winner_by_dimension: Dict[str, str]


class ExplainResponse(BaseModel):
    explanation: str
    top_features: List[Dict[str, Any]]
    persona_drivers: List[str]


class PolicySimulateResponse(BaseModel):
    scored_flights: List[Dict[str, Any]]
    compliant_count: int
    non_compliant_count: int
    violations_summary: Dict[str, int]


class AnalyticsResponse(BaseModel):
    metrics: Dict[str, Any]
    top_airlines: List[Dict[str, Any]]
    top_routes: List[Dict[str, Any]]
    selection_by_rank: List[Dict[str, Any]]


class AdvisorRequest(BaseModel):
    flights: List[FlightInput] = Field(..., description="Flight options for one session")
    persona_id: str = Field("consultant")
    company_id: Optional[int] = None
    use_llm: bool = Field(True, description="Use Ollama LLM; falls back to template if unavailable")


class AdvisorResponse(BaseModel):
    summary: str
    top_flight_id: Optional[int]
    persona: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    policies_loaded: bool
    version: str = "1.0.0"
