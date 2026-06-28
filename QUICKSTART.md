# FlightRank: Quick Start Guide

## Setup (5 minutes)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Create data directories
mkdir -p data/processed models

# 3. Verify dataset is in place
ls -lh dataset/train.parquet dataset/test.parquet
```

## Phase 1: Data Exploration (30 minutes)

```bash
# Run the EDA notebook
jupyter notebook notebooks/01_EDA.ipynb
```

**What you'll learn:**
- Dataset structure and size
- Traveler characteristics
- Flight characteristics
- Search session statistics
- Data quality issues

**Output:**
- `data/processed/flights_extracted.parquet`
- `data/processed/pricing_extracted.parquet`

## Phase 2-3: Data Validation & Cleaning (20 minutes)

```python
import pandas as pd
from src.validation import validate_flight_data
from src.preprocessing import extract_and_preprocess_flights

# Load data
train_df = pd.read_parquet('dataset/train.parquet')

# Validate
cleaned_df, report = validate_flight_data(train_df)

# Preprocess
flights_df, pricing_df = extract_and_preprocess_flights(train_df)

# Save
flights_df.to_parquet('data/processed/flights_cleaned.parquet', index=False)
pricing_df.to_parquet('data/processed/pricing_cleaned.parquet', index=False)
```

## Phase 4: Feature Engineering (45 minutes)

```python
import pandas as pd
from src.feature_engineering import engineer_features

# Load cleaned data
flights_df = pd.read_parquet('data/processed/flights_cleaned.parquet')

# Engineer features
features_df = engineer_features(flights_df)

# Save
features_df.to_parquet('data/processed/features_engineered.parquet', index=False)

print(f"Engineered {len(features_df.columns)} features")
```

**Features created:**
- Time: 10+ features (hour, day, morning, red-eye, weekend, etc.)
- Pricing: 5+ features (price, taxes, flexibility)
- Flight: 5+ features (airline, cabin, position)
- Route: 3+ features (domestic, round-trip)
- Traveler: 5+ features (VIP, frequent flyer, company)
- **Group-wise: 10+ features ⭐ (price rank, percentile, difference from cheapest)**
- Interaction: 5+ features (VIP×Cabin, Price×Duration)

## Phase 5: Train Ranking Models (60 minutes)

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from src.ranking import RankingModelTrainer

# Load features
features_df = pd.read_parquet('data/processed/features_engineered.parquet')

# Create target (1 if user clicked, 0 otherwise)
# For now, use position as proxy: top 3 = 1, rest = 0
features_df['clicked'] = (features_df['position_in_search'] <= 3).astype(int)

# Prepare data
trainer = RankingModelTrainer()
X, y, groups = trainer.prepare_data(features_df, target_col='clicked')

# Split by group (prevent leakage)
gkf = GroupKFold(n_splits=5)
train_idx, test_idx = next(gkf.split(X, groups=groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train, groups_test = groups[train_idx], groups[test_idx]

# Train baseline models
trainer.train_baseline_models(X_train, y_train, groups_train)

# Train ranking models
trainer.train_ranking_models(X_train, y_train, groups_train)

# Evaluate
results = trainer.evaluate_models(X_test, y_test, groups_test)

# Save best model
trainer.save_model('lightgbm_lambdarank', 'models/best_ranker.pkl')
```

**Expected Results:**
- HitRate@3: 0.40-0.50
- NDCG@3: 0.55-0.70
- MRR: 0.45-0.60

## Phase 6-12: Advanced Analysis (Optional)

### Ablation Studies
```python
# Remove group-wise features and evaluate
# Remove time features and evaluate
# Remove interaction features and evaluate
# Compare performance to understand feature importance
```

### Error Analysis
```python
# Identify failure modes:
# - VIP flights
# - Business class
# - International flights
# - Expensive flights
# - Round trips
```

### SHAP Explainability
```python
import shap

# Load best model
model = trainer.load_model('models/best_ranker.pkl')

# Create SHAP explainer
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# Visualize
shap.summary_plot(shap_values, X_test, feature_names=trainer.feature_names)
```

## Phase 13-17: Recommendation Orchestration (Optional)

```python
from src.recommendation_engine import RecommendationEngine
from src.policy_engine import PolicyEngine
from src.personas import PersonaEngine

# Initialize engines
rec_engine = RecommendationEngine(model)
policy_engine = PolicyEngine()
persona_engine = PersonaEngine()

# Get recommendations
flights = [...]  # List of flights
recommendations = rec_engine.recommend(
    flights=flights,
    policy_engine=policy_engine,
    persona_engine=persona_engine,
    persona='executive'
)

# Output: Ranked flights with explanations
for rec in recommendations:
    print(f"{rec['rank']}. {rec['airline']} - ₹{rec['price']}")
    print(f"   Score: {rec['score']:.3f}")
    print(f"   Why: {rec['explanation']}")
```

## Phase 18-20: Production Platform (Optional)

```bash
# Start FastAPI server
cd api
pip install -r requirements.txt
uvicorn main:app --reload

# API will be available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

## Key Metrics to Track

### Ranking Quality
- HitRate@3: Did user's choice appear in top 3?
- NDCG@3: Ranking quality
- MRR: Average position of correct choice
- MAP@3: Mean average precision

### Business Value
- Policy Compliance %: Recommendations within policy
- Estimated Savings: vs. average option
- Recommendation Diversity: Top 5 from different airlines

## Common Issues & Solutions

### Issue: Data Leakage
**Problem:** Same search session in train and test
**Solution:** Use GroupKFold with group='ranker_id'

### Issue: Imbalanced Target
**Problem:** Most flights are not clicked
**Solution:** Use ranking loss functions (LambdaRank, LambdaMART)

### Issue: Missing Values
**Problem:** Some flights missing duration, baggage, etc.
**Solution:** Fill with group statistics or default values

### Issue: Slow Training
**Problem:** Large dataset takes long to train
**Solution:** Use LightGBM (faster) or sample data for testing

## Next Steps

1. ✅ Run Phase 1 (EDA)
2. ✅ Run Phases 2-3 (Validation & Cleaning)
3. ✅ Run Phase 4 (Feature Engineering)
4. ✅ Run Phase 5 (Train Models)
5. 📋 Run Phases 6-12 (Advanced Analysis)
6. 📋 Run Phases 13-17 (Recommendation Orchestration)
7. 📋 Run Phases 18-20 (Production Platform)

## Resources

- **Docs:** `docs/RESEARCH.md` - Learning-to-Rank overview
- **Code:** `src/` - All modules
- **Notebooks:** `notebooks/` - Detailed analysis
- **README:** `README.md` - Full documentation

## Questions?

Check the relevant documentation:
- Feature engineering: `src/feature_engineering.py`
- Ranking models: `src/ranking.py`
- Utilities: `src/utils.py`
- Research: `docs/RESEARCH.md`
