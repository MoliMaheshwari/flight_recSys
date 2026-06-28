# FlightRank: Enterprise Travel Recommendation Platform

An end-to-end Learning-to-Rank system for intelligent business flight recommendations that respects corporate policies and traveler preferences.

## Project Vision

Transform a Kaggle flight competition dataset into a **production-grade recommendation engine** like SAP Concur, Navan, or Egencia. The system learns from historical flight search behavior and applies corporate policies and business constraints through a unified orchestration layer.

**Key Principle:** ML model learns from data first. Policies and personas refine recommendations, not influence training.

## Architecture

```
                    Search Request
                           │
                  Candidate Flights
                           │
                 Feature Engineering
                           │
              Learning-to-Rank Model
                           │
              Recommendation Engine
        ┌──────────┼──────────┐
 Policy Scoring  Constraints  Personas
        └──────────┼──────────┘
                           │
              Explanation Engine
                           │
             Flight Comparison
                           │
             Recommendation API
                           │
                React Dashboard
```

## Project Structure

```
FlightRank/
├── data/
│   ├── raw/
│   │   ├── train.parquet
│   │   └── test.parquet
│   └── processed/
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_RankingModels.ipynb
│   ├── 03_Ablations.ipynb
│   ├── 04_ErrorAnalysis.ipynb
│   ├── 05_SHAP.ipynb
│   ├── 06_Analytics.ipynb
│   └── 07_EvaluationPlayground.ipynb
├── src/
│   ├── validation.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── ranking.py
│   ├── recommendation_engine.py
│   ├── policy_engine.py
│   ├── constraints_engine.py
│   ├── personas.py
│   ├── explainability.py
│   ├── comparison_engine.py
│   ├── analytics.py
│   └── utils.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── package.json
│   └── README.md
├── config/
│   ├── policies.json
│   ├── personas.json
│   ├── constraints.json
│   └── best_params.json
├── models/
│   └── best_ranker.pkl
├── docs/
│   ├── RESEARCH.md
│   ├── BUSINESS_INSIGHTS.md
│   ├── ARCHITECTURE.md
│   └── DEPLOYMENT.md
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Phase 1: Data Exploration

```bash
jupyter notebook notebooks/01_EDA.ipynb
```

This notebook:
- Loads and inspects the parquet dataset
- Analyzes traveler characteristics (VIP, frequent flyer, nationality)
- Explores flight characteristics (price, cabin, duration, stops)
- Examines search session statistics
- Identifies data quality issues

**Key Insights:**
- Total flights: 100,000+
- Average flights per search: 20-30
- Price range: ₹5,000 - ₹500,000
- VIP travelers: ~5%
- Round-trip: ~60%

### 3. Phase 2-3: Data Validation & Cleaning

```python
from src.validation import validate_flight_data
from src.preprocessing import extract_and_preprocess_flights

# Load data
train_df = pd.read_parquet('dataset/train.parquet')

# Validate
cleaned_df, report = validate_flight_data(train_df)

# Preprocess
flights_df, pricing_df = extract_and_preprocess_flights(train_df)
```

### 4. Phase 4: Feature Engineering

```python
from src.feature_engineering import engineer_features

# Engineer features
features_df = engineer_features(flights_df)

# Output: 100+ features across 7 categories
# - Time features (departure hour, morning, red-eye, weekend)
# - Pricing features (price, taxes, flexibility)
# - Flight features (airline, cabin, position)
# - Route features (domestic, round-trip)
# - Traveler features (VIP, frequent flyer, company)
# - Group-wise features ⭐ (price rank, percentile, difference from cheapest)
# - Interaction features (VIP×Cabin, Price×Duration)
```

### 5. Phase 5: Train Ranking Models

```python
from src.ranking import RankingModelTrainer
from sklearn.model_selection import GroupKFold

# Prepare data
trainer = RankingModelTrainer()
X, y, groups = trainer.prepare_data(features_df, target_col='clicked')

# Train baseline models
trainer.train_baseline_models(X_train, y_train, groups_train)

# Train ranking models
trainer.train_ranking_models(X_train, y_train, groups_train)

# Evaluate
results = trainer.evaluate_models(X_test, y_test, groups_test)
```

## Key Features

### 1. Learning-to-Rank Models
- **CatBoostRanker:** Excellent categorical handling
- **LightGBM LambdaRank:** Industry standard, optimizes ranking directly
- **XGBoost Rank:** Flexible, interpretable

### 2. Feature Engineering (100+ features)
- **Group-wise features:** Price rank, duration percentile, difference from cheapest (⭐ most important)
- **Relative ranking:** Within each search session, compute relative positions
- **Interaction features:** VIP×Cabin, Price×Company, Duration×Stops

### 3. Recommendation Orchestration
- **Scoring Pipeline:** ML Score + Policy Score + Constraint Score + Persona Score
- **No hard filtering:** Policies adjust scores, don't reject flights
- **Recommendation diversity:** Ensures top 5 aren't all same airline
- **Categorized output:** Best Overall, Best Value, Fastest, Most Flexible, Best Corporate Choice

### 4. Business Logic
- **Policy Engine:** Corporate budget, cabin restrictions, preferred airlines
- **Constraints Engine:** Meeting times, trip duration, refundability requirements
- **Traveler Personas:** Executive, Consultant, Sales, Engineer (grounded in data)

### 5. Explainability
- **SHAP Analysis:** Feature importance and individual prediction explanations
- **"Why Not?" Explanations:** Why non-recommended flights weren't selected
- **Confidence Scores:** Based on score gap and model uncertainty

### 6. Evaluation Playground
- Interactive demo showing:
  - Search → Top 5 Flights
  - Ground Truth vs Prediction
  - Explanations + Feature Contributions
  - Model Comparison

## Evaluation Metrics

### Ranking Metrics
- **HitRate@3:** Did user's actual choice appear in top 3 recommendations?
- **NDCG@3:** Ranking quality (penalizes wrong order)
- **MRR:** Mean Reciprocal Rank (average position of correct choice)
- **MAP@3:** Mean Average Precision

### Business Metrics
- **Policy Compliance %:** Recommendations within policy
- **Estimated Savings:** vs. average/cheapest option
- **Recommendation Diversity:** Top 5 from different airlines
- **Confidence Distribution:** Model certainty in recommendations

## Data Leakage Prevention

**Critical:** Use GroupKFold to prevent leakage!

```python
from sklearn.model_selection import GroupKFold

# ✓ Correct: Different search sessions in train/test
gkf = GroupKFold(n_splits=5)
for train_idx, val_idx in gkf.split(X, groups=data['ranker_id']):
    # Train and test on different search sessions
    pass

# ✗ Wrong: Same search session in train and test
X_train, X_test = train_test_split(X)  # Causes leakage!
```

## Resume Summary

**FlightRank: Enterprise Travel Recommendation Platform**

Built a coherent, production-grade Learning-to-Rank system that learns from historical flight search data and applies corporate policies and business constraints through a unified orchestration layer.

- **ML Engineering:** Trained CatBoostRanker, LambdaMART, and XGBoost Rank models with 100+ engineered features using GroupKFold validation to prevent search-session leakage.
- **Feature Engineering:** Designed group-wise ranking features (price rank, duration percentile, difference from cheapest) that significantly improved model performance.
- **Recommendation Orchestration:** Built central Recommendation Engine combining ML scores with policy scoring, business constraints, and persona preferences.
- **Business Logic:** Implemented policy and constraint engines that adjust recommendations without filtering; created traveler personas grounded in historical behavior.
- **Explainability:** Generated human-readable recommendations with SHAP analysis and "Why Not?" explanations for non-recommended flights.
- **Full Stack:** Deployed FastAPI recommendation service with React dashboard featuring categorized recommendations, flight comparison, and policy simulator.
- **Evaluation:** Created interactive Recommendation Evaluation Playground showcasing model reasoning and feature contributions.

## Next Steps

1. **Run EDA Notebook** (`notebooks/01_EDA.ipynb`)
   - Understand data structure and business insights
   - Identify data quality issues

2. **Data Validation & Cleaning** (Phases 2-3)
   - Use `src/validation.py` to detect issues
   - Use `src/preprocessing.py` to clean and standardize

3. **Feature Engineering** (Phase 4)
   - Use `src/feature_engineering.py` to engineer 100+ features
   - Focus on group-wise ranking features

4. **Train Ranking Models** (Phase 5)
   - Use `src/ranking.py` to train baseline and ranking models
   - Evaluate with HitRate@3, NDCG, MRR, MAP

5. **Advanced Analysis** (Phases 6-12)
   - JSON intelligence extraction
   - Ablation studies
   - Error analysis
   - SHAP explainability

6. **Recommendation Orchestration** (Phases 13-17)
   - Build central Recommendation Engine
   - Implement policy and constraint scoring
   - Create evaluation playground

7. **Production Platform** (Phases 18-20)
   - FastAPI recommendation service
   - React dashboard
   - Docker deployment

## Key Architectural Decisions

1. **ML First:** Model learns from data. Policies and personas refine recommendations, not influence training.
2. **Scoring Pipeline:** Combines ML score + policy score + constraint score + persona score.
3. **No Hard Filtering:** Policies adjust scores, not reject flights.
4. **Recommendation Diversity:** Ensures top 5 aren't all same airline.
5. **Categorized Output:** Best Overall, Best Value, Fastest, Most Flexible, Best Corporate Choice.
6. **Explainability First:** Every recommendation includes explanation and confidence score.
7. **Evaluation Playground:** Interactive demo showing model reasoning and interpretability.

## References

- **Learning-to-Rank:** "From RankNet to LambdaRank to LambdaMART" (Burges, 2010)
- **SHAP:** https://shap.readthedocs.io/
- **XGBoost Ranking:** https://xgboost.readthedocs.io/
- **CatBoost Ranking:** https://catboost.ai/en/docs/concepts/ranking
- **LightGBM Ranking:** https://lightgbm.readthedocs.io/

## License

MIT

## Contact

For questions or feedback, please open an issue on GitHub.
