# FlightRank: Research & Problem Understanding

## Learning-to-Rank (LTR) Overview

### What is Learning-to-Rank?
Learning-to-Rank is a machine learning approach to solve ranking problems. Unlike classification (predicting a single label) or regression (predicting a continuous value), ranking models predict the relative order of items.

**Key Difference:**
- Classification: "Is this flight good?" (Yes/No)
- Regression: "What's the price?" (₹8,500)
- Ranking: "Which flight should be ranked #1, #2, #3?" (Order matters)

### Why LTR for Flight Recommendations?

In a flight search, users see 20-100+ flight options. The ranking order dramatically affects user behavior:
- **Position bias:** Users rarely scroll past position 3-5
- **Click-through rate:** Top 3 flights get 80% of clicks
- **Conversion:** Users book from top 3 recommendations 90% of the time

Therefore, **ranking quality matters more than absolute scores**.

### LTR Approaches

#### 1. Pointwise Approach
- Treat each flight independently
- Predict: "Is this flight good?" (0-1 score)
- Convert scores to rankings
- **Problem:** Ignores relative comparisons within a search

#### 2. Pairwise Approach
- Compare pairs of flights: "Is Flight A better than Flight B?"
- Learn from pairwise preferences
- **Example:** RankNet, LambdaRank, LambdaMART
- **Advantage:** Directly optimizes ranking order

#### 3. Listwise Approach
- Rank entire list of flights at once
- Optimize ranking metrics directly (NDCG, MRR)
- **Example:** LambdaMART, XGBoost Rank
- **Advantage:** Best for ranking quality

---

## Algorithms for This Project

### 1. CatBoostRanker
**Strengths:**
- Excellent categorical feature handling (airlines, airports, cabin classes)
- Built-in ranking optimization
- Handles missing values well
- Fast training

**Why it fits:**
- Flight data has many categorical features (airline codes, airport codes, cabin types)
- CatBoost automatically encodes categories

### 2. LightGBM LambdaRank
**Strengths:**
- Industry standard for ranking
- LambdaRank loss function optimizes ranking directly
- Very fast training
- Excellent for large datasets

**Why it fits:**
- Your dataset is large (395MB train, 144MB test)
- LambdaRank directly optimizes ranking metrics
- Proven in production systems

### 3. XGBoost Rank
**Strengths:**
- Flexible ranking loss functions
- Good interpretability
- Widely used in industry

**Why it fits:**
- Allows custom ranking objectives
- Good baseline for comparison

---

## Why Business Travelers Don't Always Choose Cheapest Flights

### Real-World Factors

#### 1. **Time Value**
- Executive flying for 1-day meeting: "I need to arrive by 8 AM"
- Cheapest flight departs 6 AM, arrives 10 AM (too late)
- Next flight departs 10 PM, arrives 8 AM (but overnight)
- Best option: 7 AM departure, arrives 9 AM (₹2,000 more, but solves the problem)

#### 2. **Refundability**
- Consultant with uncertain schedule: "My meeting might get cancelled"
- Cheapest flight: Non-refundable, ₹8,000
- Refundable flight: ₹10,000
- Chooses refundable (₹2,000 premium for flexibility)

#### 3. **Corporate Policy**
- Company policy: "Business class only for flights > 6 hours"
- Cheapest economy: ₹15,000
- Business class (policy-compliant): ₹35,000
- Chooses business class (policy enforcement)

#### 4. **Preferred Airline**
- Frequent flyer with 500k miles on Air India
- Cheapest flight: SpiceJet, ₹8,000
- Air India: ₹10,000
- Chooses Air India (miles + loyalty benefits worth ₹3,000+)

#### 5. **Connection Quality**
- Cheapest: 3-hour layover in Delhi (tight connection)
- Better: 2-hour layover in Mumbai (more comfortable)
- Chooses better connection (less stress, lower risk of missing flight)

#### 6. **Productivity**
- Sales rep with client call at 2 PM
- Cheapest: Arrives 1:30 PM (no time to prepare)
- Better: Arrives 11 AM (time to prepare, freshen up)
- Chooses better option (productivity matters)

### The Ranking Problem

A good ranking model learns:
- **When** to prioritize price
- **When** to prioritize time
- **When** to prioritize refundability
- **When** to prioritize airline preference
- **When** to balance multiple factors

This is exactly what Learning-to-Rank solves.

---

## Corporate Travel Systems

### Key Players
1. **SAP Concur** - Expense management + travel booking
2. **Navan** - Modern travel + expense platform
3. **Egencia** - Expedia's corporate travel arm
4. **American Express Global Business Travel** - Premium corporate travel

### Common Features
- **Policy Enforcement:** Ensure bookings comply with company policies
- **Cost Control:** Track spend, identify savings opportunities
- **Traveler Preferences:** Remember preferences (airline, seat, hotel)
- **Approval Workflows:** Require approval for out-of-policy bookings
- **Analytics:** Spend analysis, policy compliance metrics

### What They Don't Do Well
- **Personalization:** Generic recommendations for all travelers
- **Context Awareness:** Don't consider meeting times, trip duration
- **Explainability:** Users don't know why a flight was recommended
- **Trade-off Analysis:** Can't easily compare cost vs. convenience

**This is where FlightRank innovates.**

---

## Enterprise Travel Recommendation Design

### Core Principles

1. **Data-Driven:** Learn from historical behavior, not rules
2. **Policy-Aware:** Respect corporate constraints without hard filtering
3. **Context-Sensitive:** Consider meeting times, trip duration, traveler role
4. **Explainable:** Every recommendation explains itself
5. **Flexible:** Users can adjust preferences and see impact

### Scoring Framework

Instead of:
```
if price > budget:
    reject
if not preferred_airline:
    penalize
```

Use:
```
ml_score = 0.83 (from ranking model)
policy_score = +0.05 (within budget, preferred airline)
constraint_score = +0.02 (arrives before meeting)
persona_score = +0.03 (matches executive preferences)
final_score = 0.93
```

**Advantages:**
- Flexible: Can recommend out-of-policy flights if they're much better
- Transparent: Score breakdown explains the recommendation
- Learnable: Model learns which factors matter most

---

## Key Metrics for Ranking

### 1. Hit Rate @ K
- Did the user's actual choice appear in top K recommendations?
- **HitRate@3:** Did user's choice appear in top 3?
- **Why it matters:** Users rarely scroll past top 3

### 2. NDCG (Normalized Discounted Cumulative Gain)
- Measures ranking quality
- Penalizes wrong order more than missing items
- Range: 0-1 (higher is better)
- **Why it matters:** Captures ranking quality

### 3. MRR (Mean Reciprocal Rank)
- Average position of user's choice
- If user chose position 2: MRR = 1/2 = 0.5
- **Why it matters:** Measures how high the correct choice ranks

### 4. MAP (Mean Average Precision)
- Measures precision at each position
- Considers all relevant items
- **Why it matters:** Comprehensive ranking quality metric

---

## Data Leakage Prevention

### The Problem
In flight search, each `ranker_id` represents one search session with 20-100 flights.

**Wrong approach:**
```python
X_train, X_test = train_test_split(data, test_size=0.2)
```
This puts flights from the SAME search in both train and test!

**Result:** Model sees the same search in training and testing → inflated metrics

### The Solution
```python
from sklearn.model_selection import GroupKFold
gkf = GroupKFold(n_splits=5)
for train_idx, val_idx in gkf.split(X, groups=data['ranker_id']):
    # Train and test on different search sessions
```

**Why it matters:** Prevents data leakage, ensures realistic evaluation

---

## Project Scope

### What We're Building
1. **ML Pipeline:** Feature engineering → ranking model → evaluation
2. **Recommendation Engine:** Orchestrates ranking + policies + constraints
3. **Explainability:** SHAP analysis + human-readable explanations
4. **API:** FastAPI service for recommendations
5. **Dashboard:** React UI for interactive exploration
6. **Evaluation Playground:** Interactive demo of model reasoning

### What We're NOT Building
- Full booking system (just recommendations)
- Payment processing
- Inventory management
- Real-time price updates

### Why This Matters
This is an **enterprise AI recommendation platform**, not a booking website. The focus is on:
- Ranking quality
- Explainability
- Policy compliance
- Business value

---

## Success Criteria

### ML Metrics
- HitRate@3 > 0.45 (user's choice in top 3)
- NDCG > 0.65
- MRR > 0.50

### Business Metrics
- Policy compliance > 95%
- Recommendation diversity (top 5 from different airlines)
- Estimated savings vs. cheapest option

### Engineering Metrics
- API response time < 500ms
- Model inference < 100ms
- 100+ engineered features
- Comprehensive ablation studies

---

## References & Further Reading

### Learning-to-Rank
- LambdaMART: "From RankNet to LambdaRank to LambdaMART" (Burges, 2010)
- XGBoost Ranking: https://xgboost.readthedocs.io/en/latest/
- CatBoost Ranking: https://catboost.ai/en/docs/concepts/ranking

### Corporate Travel
- SAP Concur: https://www.concur.com/
- Navan: https://www.navan.com/
- Egencia: https://www.egencia.com/

### Explainability
- SHAP: https://shap.readthedocs.io/
- Feature Importance: https://christophm.github.io/interpretable-ml-book/

---

## Next Steps
1. Load and explore the flight dataset (Phase 1)
2. Validate data quality (Phase 2)
3. Clean and preprocess (Phase 3)
4. Engineer features (Phase 4)
5. Train ranking models (Phase 5)
