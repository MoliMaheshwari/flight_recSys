"""
Phase 5: Learning-to-Rank Engine

Train and evaluate ranking models:
- Baseline: Logistic Regression, Random Forest, XGBoost
- Ranking: CatBoostRanker, LightGBM LambdaRank, XGBoost Rank
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostRanker
from typing import Dict, List, Tuple, Any
import pickle
import warnings
warnings.filterwarnings('ignore')

# XGBoost / LightGBM need OpenMP (libomp) which may be missing on macOS.
# Import them defensively so the rest of the pipeline still works.
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception as _e:  # pragma: no cover
    xgb = None
    HAS_XGB = False
    warnings.warn(f"xgboost unavailable ({_e}); XGBoost models will be skipped. "
                  f"On macOS run: brew install libomp")

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception as _e:  # pragma: no cover
    lgb = None
    HAS_LGB = False
    warnings.warn(f"lightgbm unavailable ({_e}); LightGBM models will be skipped. "
                  f"On macOS run: brew install libomp")


class RankingModelTrainer:
    """Train and evaluate ranking models."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = None
        self.categorical_features = None
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'selected') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare data for ranking models.

        Args:
            df: DataFrame with engineered features and target column.
            target_col: Name of target column (default: 'selected').

        Returns:
            Tuple of (X, y, groups) where groups are per-session counts for LTR.
        """
        NON_FEATURE = {
            'ranker_id', 'flight_id', 'profile_id', 'selected',
            'departure_at', 'arrival_at', 'search_route',
            'airline', 'origin', 'destination', 'frequent_flyer',
            'operating_carrier', 'flight_number',
            target_col,
        }
        feature_cols = [
            c for c in df.columns
            if c not in NON_FEATURE
            and df[c].dtype in (np.float64, np.float32, np.int64, np.int32, np.int8, np.uint8, np.bool_)
        ]
        self.feature_names = feature_cols

        X = df[feature_cols].fillna(0).values.astype(np.float32)
        y = df[target_col].values if target_col in df.columns else np.zeros(len(df), dtype=np.int32)

        # groups: per-sample group id array (ranker_id). The caller MUST sort the
        # DataFrame by ranker_id first so each group occupies a contiguous block.
        if 'ranker_id' in df.columns:
            groups = df['ranker_id'].values
        else:
            groups = np.arange(len(df))

        self.categorical_features = [
            i for i, col in enumerate(feature_cols)
            if df[col].nunique() < 50
        ]

        return X, y, groups

    @staticmethod
    def _group_sizes(group_ids: np.ndarray) -> np.ndarray:
        """
        Convert a per-sample (contiguous) group id array into the array of
        per-group sizes required by LightGBM/XGBoost rankers.

        Assumes group_ids are contiguous (data sorted by ranker_id).
        """
        # Find boundaries where the id changes; counts of each contiguous run.
        _, idx = np.unique(group_ids, return_index=True)
        idx = np.sort(idx)
        boundaries = np.append(idx, len(group_ids))
        return np.diff(boundaries)
    
    def train_baseline_models(self, X_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray) -> Dict:
        """
        Train baseline classification models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            groups_train: Group identifiers
            
        Returns:
            Dictionary of trained models
        """
        print("="*80)
        print("TRAINING BASELINE MODELS")
        print("="*80)
        
        models = {}
        
        # Logistic Regression
        print("\n1. Logistic Regression...")
        lr = LogisticRegression(random_state=self.random_state, max_iter=1000)
        lr.fit(X_train, y_train)
        models['logistic_regression'] = lr
        print(f"   Trained on {len(X_train)} samples")
        
        # Random Forest
        print("\n2. Random Forest...")
        rf = RandomForestClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
        rf.fit(X_train, y_train)
        models['random_forest'] = rf
        print(f"   Trained on {len(X_train)} samples")
        
        # XGBoost
        if HAS_XGB:
            print("\n3. XGBoost Classifier...")
            xgb_clf = xgb.XGBClassifier(n_estimators=100, random_state=self.random_state, n_jobs=-1)
            xgb_clf.fit(X_train, y_train)
            models['xgboost_classifier'] = xgb_clf
            print(f"   Trained on {len(X_train)} samples")
        else:
            print("\n3. XGBoost Classifier... SKIPPED (xgboost unavailable)")
        
        self.models.update(models)
        return models
    
    def train_ranking_models(self, X_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray) -> Dict:
        """
        Train Learning-to-Rank models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            groups_train: Group identifiers
            
        Returns:
            Dictionary of trained models
        """
        print("\n" + "="*80)
        print("TRAINING RANKING MODELS")
        print("="*80)
        
        models = {}

        # Per-group sizes for LightGBM / XGBoost (data must be sorted by ranker_id)
        group_sizes = self._group_sizes(groups_train)

        # LightGBM LambdaRank
        if not HAS_LGB:
            print("\n1. LightGBM LambdaRank... SKIPPED (lightgbm unavailable)")
        else:
            print("\n1. LightGBM LambdaRank...")
            try:
                lgb_model = lgb.LGBMRanker(
                    objective='lambdarank',
                    metric='ndcg',
                    num_leaves=31,
                    learning_rate=0.05,
                    n_estimators=100,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                lgb_model.fit(
                    X_train, y_train,
                    group=group_sizes,
                )
                models['lightgbm_lambdarank'] = lgb_model
                print(f"   Trained on {len(X_train)} samples, {len(group_sizes)} groups")
            except Exception as e:
                print(f"   Error: {e}")

        # XGBoost Rank
        if not HAS_XGB:
            print("\n2. XGBoost Rank... SKIPPED (xgboost unavailable)")
        else:
            print("\n2. XGBoost Rank...")
            try:
                xgb_rank = xgb.XGBRanker(
                    objective='rank:ndcg',
                    eval_metric='ndcg',
                    n_estimators=100,
                    learning_rate=0.05,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                xgb_rank.fit(
                    X_train, y_train,
                    group=group_sizes,
                    verbose=False
                )
                models['xgboost_rank'] = xgb_rank
                print(f"   Trained on {len(X_train)} samples, {len(group_sizes)} groups")
            except Exception as e:
                print(f"   Error: {e}")
        
        # CatBoostRanker
        print("\n3. CatBoostRanker...")
        try:
            cat_rank = CatBoostRanker(
                iterations=100,
                learning_rate=0.05,
                random_state=self.random_state,
                verbose=0,
            )
            # CatBoost requires group_id sorted/contiguous (data sorted by ranker_id).
            cat_rank.fit(
                X_train, y_train,
                group_id=groups_train,
                verbose=0
            )
            models['catboost_ranker'] = cat_rank
            print(f"   Trained on {len(X_train)} samples")
        except Exception as e:
            print(f"   Error: {e}")
        
        self.models.update(models)
        return models
    
    def evaluate_models(self, X_test: np.ndarray, y_test: np.ndarray, groups_test: np.ndarray) -> Dict:
        """
        Evaluate all trained models.
        
        Args:
            X_test: Test features
            y_test: Test labels
            groups_test: Group identifiers
            
        Returns:
            Dictionary of evaluation results
        """
        from src.utils import MetricsCalculator
        
        print("\n" + "="*80)
        print("MODEL EVALUATION")
        print("="*80)
        
        results = {}
        
        for model_name, model in self.models.items():
            print(f"\n{model_name}:")
            
            # Get predictions
            if hasattr(model, 'predict_proba'):
                y_pred = model.predict_proba(X_test)[:, 1]
            else:
                y_pred = model.predict(X_test)
            
            # Calculate metrics per group
            hit_rates = []
            ndcgs = []
            mrrs = []
            
            unique_groups = np.unique(groups_test)
            for group in unique_groups:
                mask = groups_test == group
                if mask.sum() > 0:
                    y_true_group = y_test[mask]
                    y_pred_group = y_pred[mask]
                    
                    hit_rate = MetricsCalculator.hit_rate_at_k(y_true_group, y_pred_group, k=3)
                    ndcg = MetricsCalculator.ndcg_at_k(y_true_group, y_pred_group, k=3)
                    mrr = MetricsCalculator.mrr(y_true_group, y_pred_group)
                    
                    hit_rates.append(hit_rate)
                    ndcgs.append(ndcg)
                    mrrs.append(mrr)
            
            # Average metrics
            avg_hit_rate = np.mean(hit_rates) if hit_rates else 0
            avg_ndcg = np.mean(ndcgs) if ndcgs else 0
            avg_mrr = np.mean(mrrs) if mrrs else 0
            
            results[model_name] = {
                'hit_rate@3': avg_hit_rate,
                'ndcg@3': avg_ndcg,
                'mrr': avg_mrr,
            }
            
            print(f"  HitRate@3: {avg_hit_rate:.4f}")
            print(f"  NDCG@3: {avg_ndcg:.4f}")
            print(f"  MRR: {avg_mrr:.4f}")
        
        print("\n" + "="*80)
        return results
    
    def save_model(self, model_name: str, filepath: str):
        """Save a trained model."""
        if model_name in self.models:
            with open(filepath, 'wb') as f:
                pickle.dump(self.models[model_name], f)
            print(f"Saved {model_name} to {filepath}")
    
    def load_model(self, filepath: str) -> Any:
        """Load a trained model."""
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        return model
