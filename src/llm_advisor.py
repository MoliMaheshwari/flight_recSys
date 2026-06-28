"""
Phase 19: LLM-Powered Advisor  ⭐⭐⭐⭐⭐

Uses a local LLM (Ollama) to generate natural-language recommendation summaries.

Example output:
  "Flight SU-203 is recommended because it is 12% cheaper than average,
   complies with policy, avoids overnight layovers, and saves 45 minutes
   vs the next-best option. If flexibility matters more, consider Flight
   S7-821 which offers a refundable fare at a 15% premium."

Requirements:
  - Ollama running locally: https://ollama.ai
  - Model pulled: ollama pull llama3

Usage:
    advisor = LLMAdvisor()
    summary = advisor.recommend_summary(top_flight, alternatives, persona_id='executive')
"""

import json
from typing import Any, Dict, List, Optional

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3"


def _call_ollama(prompt: str, model: str = DEFAULT_MODEL, timeout: int = 30) -> str:
    """Call Ollama local API and return generated text."""
    if not REQUESTS_AVAILABLE:
        return "[requests not installed]"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3, "max_tokens": 300},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        return f"[LLM unavailable: {e}]"


def _build_prompt(
    top_flight: Dict,
    alternatives: List[Dict],
    persona_id: str,
    policy_score: float,
) -> str:
    """Build a structured prompt for the LLM."""
    alt_lines = "\n".join(
        f"  - {a.get('airline','?')} | Price: {a.get('price', 0):.0f} | "
        f"Duration: {a.get('duration_min', 0):.0f}min | Cabin: {a.get('cabin','?')} | "
        f"Score: {a.get('tradeoff_score', 0):.3f}"
        for a in alternatives[:3]
    )

    prompt = f"""You are a corporate travel advisor. Given the following flight recommendation data, 
write a concise 2-3 sentence natural language recommendation for a {persona_id} traveler.
Be specific about numbers. Mention savings, time, and policy compliance.

RECOMMENDED FLIGHT:
  Airline: {top_flight.get('airline')}
  Price: {top_flight.get('price', 0):.0f}
  Duration: {top_flight.get('duration_min', 0):.0f} minutes
  Cabin: {top_flight.get('cabin')}
  Stops: {top_flight.get('stops', 0)}
  Policy Score: {policy_score:.2f} (1.0 = fully compliant)
  Explanation: {top_flight.get('explanation', '')}

ALTERNATIVE OPTIONS:
{alt_lines}

Write a recommendation summary (2-3 sentences, no bullet points):"""
    return prompt


class LLMAdvisor:
    """
    Generates natural language flight recommendation summaries using a local LLM.
    Falls back to template-based text if Ollama is unavailable.
    """

    def __init__(self, model: str = DEFAULT_MODEL, use_llm: bool = True):
        self.model = model
        self.use_llm = use_llm

    def recommend_summary(
        self,
        top_flight: Dict[str, Any],
        alternatives: List[Dict[str, Any]],
        persona_id: str = "consultant",
        policy_score: float = 1.0,
    ) -> str:
        """
        Generate a natural language summary for the top recommended flight.

        Args:
            top_flight: Dict from RecommendationEngine.recommend()['recommendations'][0].
            alternatives: List of other recommended flights.
            persona_id: Traveler persona for tone.
            policy_score: Policy compliance score (0–1).

        Returns:
            Natural language recommendation string.
        """
        if self.use_llm:
            prompt = _build_prompt(top_flight, alternatives, persona_id, policy_score)
            result = _call_ollama(prompt, self.model)
            if not result.startswith("[LLM unavailable"):
                return result

        # Fallback: template-based
        return self._template_summary(top_flight, alternatives, persona_id, policy_score)

    def _template_summary(
        self,
        top_flight: Dict[str, Any],
        alternatives: List[Dict[str, Any]],
        persona_id: str,
        policy_score: float,
    ) -> str:
        """Rule-based fallback summary."""
        airline = top_flight.get("airline", "?")
        price = float(top_flight.get("price", 0))
        duration = float(top_flight.get("duration_min", 0))
        cabin = top_flight.get("cabin", "Economy")
        stops = int(top_flight.get("stops", 0))
        explanation = top_flight.get("explanation", "")

        stop_str = "direct" if stops == 0 else f"{stops}-stop"
        dur_str = f"{int(duration)//60}h {int(duration)%60}m"
        compliance = "fully compliant with policy" if policy_score >= 0.9 else f"policy score {policy_score:.0%}"

        summary = (
            f"Flight {airline} is recommended: {cabin}, {stop_str}, {dur_str}, "
            f"priced at {price:,.0f}, {compliance}."
        )

        if alternatives:
            alt = alternatives[0]
            alt_price = float(alt.get("price", 0))
            diff = alt_price - price
            if abs(diff) > 100:
                direction = "saves" if diff > 0 else "costs"
                summary += f" This {direction} {abs(diff):,.0f} vs the next option ({alt.get('airline','?')})."

        return summary

    def why_not_summary(self, not_chosen: Dict, chosen: Dict, why_not_text: str) -> str:
        """Explain in natural language why a flight was not recommended."""
        prompt = f"""In 1-2 sentences, explain to a corporate traveler why this flight was NOT recommended.

NOT recommended: {not_chosen.get('airline')} | Price: {not_chosen.get('price', 0):.0f} | 
Duration: {not_chosen.get('duration_min', 0):.0f}min | Cabin: {not_chosen.get('cabin')}

Recommended instead: {chosen.get('airline')} | Price: {chosen.get('price', 0):.0f} | 
Duration: {chosen.get('duration_min', 0):.0f}min | Cabin: {chosen.get('cabin')}

System reason: {why_not_text}

Explanation:"""

        if self.use_llm:
            result = _call_ollama(prompt, self.model)
            if not result.startswith("[LLM unavailable"):
                return result

        return f"Not recommended: {why_not_text}"
