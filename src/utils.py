"""
Utility functions for FlightRank project.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any


# Major airlines
MAJOR_AIRLINES = {
    'AI': 'Air India',
    'SU': 'Aeroflot',
    'BA': 'British Airways',
    'LH': 'Lufthansa',
    'AF': 'Air France',
    'KL': 'KLM',
    'S7': 'S7 Airlines',
    'EK': 'Emirates',
    'QF': 'Qantas',
    'SQ': 'Singapore Airlines',
}

# Cabin classes
CABIN_CLASSES = {
    1: 'Economy',
    2: 'Business',
    3: 'First',
    4: 'Premium Economy',
}

# Common airports
MAJOR_AIRPORTS = {
    'DEL': 'Delhi',
    'BOM': 'Mumbai',
    'BLR': 'Bangalore',
    'CCU': 'Kolkata',
    'MAA': 'Chennai',
    'HYD': 'Hyderabad',
    'COK': 'Kochi',
    'PNQ': 'Pune',
}


def get_airline_name(code: str) -> str:
    """Get airline name from code."""
    return MAJOR_AIRLINES.get(code, code)


def get_cabin_name(code: int) -> str:
    """Get cabin class name from code."""
    return CABIN_CLASSES.get(code, f'Class {code}')


def get_airport_name(code: str) -> str:
    """Get airport name from code."""
    return MAJOR_AIRPORTS.get(code, code)


def is_major_airline(code: str) -> bool:
    """Check if airline is a major carrier."""
    return code in MAJOR_AIRLINES


def parse_duration(duration_str: str) -> float:
    """
    Parse duration string to minutes.
    
    Args:
        duration_str: Duration in format "HH:MM:SS"
        
    Returns:
        Duration in minutes
    """
    if pd.isna(duration_str):
        return np.nan
    
    try:
        parts = str(duration_str).split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = int(parts[2]) if len(parts) > 2 else 0
        
        total_minutes = hours * 60 + minutes + seconds / 60
        return total_minutes
    except:
        return np.nan


def calculate_price_percentile(price: float, prices: List[float]) -> float:
    """
    Calculate price percentile within a list of prices.
    
    Args:
        price: Individual price
        prices: List of prices
        
    Returns:
        Percentile (0-1)
    """
    if not prices or pd.isna(price):
        return np.nan
    
    prices_array = np.array(prices)
    percentile = (prices_array < price).sum() / len(prices_array)
    return percentile


def calculate_score_gap(scores: List[float]) -> float:
    """
    Calculate gap between top 2 scores.
    
    Args:
        scores: List of scores
        
    Returns:
        Gap between top and second score
    """
    if len(scores) < 2:
        return 0.0
    
    sorted_scores = sorted(scores, reverse=True)
    return sorted_scores[0] - sorted_scores[1]


def normalize_price(price: float, min_price: float, max_price: float) -> float:
    """
    Normalize price to 0-1 range.
    
    Args:
        price: Price to normalize
        min_price: Minimum price in range
        max_price: Maximum price in range
        
    Returns:
        Normalized price (0-1)
    """
    if max_price == min_price:
        return 0.5
    
    return (price - min_price) / (max_price - min_price)


def normalize_duration(duration: float, min_duration: float, max_duration: float) -> float:
    """
    Normalize duration to 0-1 range.
    
    Args:
        duration: Duration to normalize (in minutes)
        min_duration: Minimum duration in range
        max_duration: Maximum duration in range
        
    Returns:
        Normalized duration (0-1)
    """
    if max_duration == min_duration:
        return 0.5
    
    return (duration - min_duration) / (max_duration - min_duration)


def create_train_test_split_by_group(df: pd.DataFrame, group_col: str, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data by group to avoid leakage.
    
    Args:
        df: DataFrame to split
        group_col: Column name for grouping (e.g., 'ranker_id')
        test_size: Fraction of groups for test set
        random_state: Random seed
        
    Returns:
        Tuple of (train_df, test_df)
    """
    np.random.seed(random_state)
    
    groups = df[group_col].unique()
    n_test = int(len(groups) * test_size)
    
    test_groups = np.random.choice(groups, size=n_test, replace=False)
    
    test_df = df[df[group_col].isin(test_groups)]
    train_df = df[~df[group_col].isin(test_groups)]
    
    print(f"Train: {len(train_df)} flights ({len(train_df[group_col].unique())} sessions)")
    print(f"Test: {len(test_df)} flights ({len(test_df[group_col].unique())} sessions)")
    
    return train_df, test_df


class MetricsCalculator:
    """Calculate ranking metrics."""
    
    @staticmethod
    def hit_rate_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
        """
        Calculate Hit Rate @ K.
        
        Args:
            y_true: True labels (1 for relevant, 0 for irrelevant)
            y_pred: Predicted scores
            k: Top-K to consider
            
        Returns:
            Hit rate (0-1)
        """
        top_k_indices = np.argsort(y_pred)[-k:]
        return float(np.any(y_true[top_k_indices] == 1))
    
    @staticmethod
    def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
        """
        Calculate NDCG @ K.
        
        Args:
            y_true: True labels
            y_pred: Predicted scores
            k: Top-K to consider
            
        Returns:
            NDCG score (0-1)
        """
        # Effective k cannot exceed the number of items in this group
        k_eff = min(k, len(y_true))
        if k_eff == 0:
            return 0.0

        # Sort by predicted scores
        sorted_indices = np.argsort(y_pred)[::-1][:k_eff]
        sorted_true = y_true[sorted_indices]

        # Discounts sized to the actual number of ranked items
        discounts = np.log2(np.arange(2, k_eff + 2))

        # Calculate DCG
        gains = 2 ** sorted_true - 1
        dcg = np.sum(gains / discounts)

        # Calculate IDCG
        ideal_sorted = np.sort(y_true)[::-1][:k_eff]
        ideal_gains = 2 ** ideal_sorted - 1
        idcg = np.sum(ideal_gains / discounts)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def mrr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Reciprocal Rank.
        
        Args:
            y_true: True labels
            y_pred: Predicted scores
            
        Returns:
            MRR (0-1)
        """
        sorted_indices = np.argsort(y_pred)[::-1]
        
        for rank, idx in enumerate(sorted_indices, 1):
            if y_true[idx] == 1:
                return 1.0 / rank
        
        return 0.0
    
    @staticmethod
    def map_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3) -> float:
        """
        Calculate Mean Average Precision @ K.
        
        Args:
            y_true: True labels
            y_pred: Predicted scores
            k: Top-K to consider
            
        Returns:
            MAP score (0-1)
        """
        sorted_indices = np.argsort(y_pred)[::-1][:k]
        sorted_true = y_true[sorted_indices]
        
        precisions = []
        num_relevant = 0
        
        for i, is_relevant in enumerate(sorted_true, 1):
            if is_relevant == 1:
                num_relevant += 1
                precisions.append(num_relevant / i)
        
        if num_relevant == 0:
            return 0.0
        
        return sum(precisions) / num_relevant
