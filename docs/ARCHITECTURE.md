# Architecture — FlightRank

Enterprise travel recommendation platform: Learning-to-Rank core + business policy +
personas + explainability, served via FastAPI and a React frontend.

## High-Level Flow

```
                 ┌──────────────────────────────────────────────┐
   raw parquet → │  preprocessing.py  →  feature_engineering.py  │
                 └──────────────────────────────────────────────┘
                                     │ (engineered features)
                                     ▼
        ┌────────────────────────────────────────────────────────────┐
        │                  recommendation_engine.py                   │
        │                                                              │
        │   ML score        policy score        persona score         │
        │   (ranking.py)    (policy_engine.py)  (personas.py)         │
        │        └──────────────┬───────────────────┘                 │
        │                       ▼                                      │
        │              tradeoff_engine.py  (sliders → composite)       │
        │                       ▼                                      │
        │   explainability.py   comparison_engine.py   llm_advisor.py  │
        └────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                       api/main.py (FastAPI)  ──►  frontend/ (React)
```

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Data | `src/validation.py` | Detect bad records (missing airline, negative price, dupes). |
| Data | `src/preprocessing.py` | Flatten/clean flat parquet, parse datetimes/durations, standardize. |
| Features | `src/feature_engineering.py` | 7 feature families incl. group-wise relative ranks. |
| Model | `src/ranking.py` | Baselines + LambdaRank/XGBRank/CatBoostRanker, GroupKFold eval. |
| Business | `src/policy_engine.py` | Corporate policy → compliance score (soft, not filter). |
| Business | `src/personas.py` | 4 personas → preference-weighted scores. |
| Decision | `src/tradeoff_engine.py` | Interactive sliders → dynamic re-rank. |
| Decision | `src/recommendation_engine.py` | Orchestrates all scores → final recs + categories. |
| XAI | `src/explainability.py` | SHAP + rule-based human-readable explanations. |
| XAI | `src/comparison_engine.py` | Side-by-side pros/cons, "Why Not?". |
| Analytics | `src/analytics.py` | Corporate spend/compliance metrics. |
| Bonus | `src/llm_advisor.py` | Ollama LLM natural-language summaries (template fallback). |
| API | `api/main.py`, `api/schemas.py` | REST endpoints + Pydantic contracts. |
| UI | `frontend/` | React + Tailwind: Search, Results, Compare, Policy Simulator. |

## Scoring Formula

```
final_score = w_ml · ml_norm + w_policy · policy_score + w_persona · persona_score
```
weights come from `config/tradeoffs.json` and are modulated live by the slider values.

## Config

- `config/policies.json` — per-company travel policies
- `config/personas.json` — persona weights
- `config/tradeoffs.json` — slider interpolation + final-score weights
- `config/best_params.json` — tuned model hyperparameters (Optuna)

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/recommend` | Rank flights for a session |
| POST | `/compare` | Compare two flights |
| POST | `/explain` | Explain a recommendation |
| POST | `/simulate_policy` | Test policy changes |
| POST | `/advisor` | LLM natural-language summary |
| GET | `/analytics` | Corporate travel analytics |
| GET | `/health` | Health check |

## Validation Strategy

`GroupShuffleSplit` / `GroupKFold` on `ranker_id` so no search session spans train and
test — prevents leakage. Metrics: HitRate@3, NDCG@3, MRR, MAP@3.
