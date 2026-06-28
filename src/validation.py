"""
Phase 2: Data Validation

Detect and report data quality issues before preprocessing.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


class FlightDataValidator:
    """Validates flight data quality and identifies issues."""
    
    def __init__(self):
        self.issues = []
        self.stats = {}
    
    def validate(self, df: pd.DataFrame) -> Dict:
        """
        Run all validation checks on the dataset.
        
        Args:
            df: DataFrame with raw flight data
            
        Returns:
            Dictionary with validation results
        """
        self.issues = []
        self.stats = {}
        
        self._check_missing_values(df)
        self._check_duplicates(df)
        self._check_invalid_prices(df)
        self._check_invalid_durations(df)
        self._check_missing_airlines(df)
        self._check_corrupted_records(df)
        
        return {
            'total_records': len(df),
            'issues_found': len(self.issues),
            'issues': self.issues,
            'stats': self.stats
        }
    
    def _check_missing_values(self, df: pd.DataFrame):
        """Check for missing values in critical fields."""
        critical_fields = ['ranker_id', 'flight_id', 'profile_id']
        
        for field in critical_fields:
            if field in df.columns:
                missing = df[field].isnull().sum()
                if missing > 0:
                    self.issues.append({
                        'type': 'missing_value',
                        'field': field,
                        'count': missing,
                        'percentage': missing / len(df) * 100
                    })
        
        # Optional fields with high missing rates
        optional_fields = ['frequent_flyer', 'corporate_tariff']
        for field in optional_fields:
            if field in df.columns:
                missing = df[field].isnull().sum()
                pct = missing / len(df) * 100
                self.stats[f'{field}_missing_pct'] = pct
    
    def _check_duplicates(self, df: pd.DataFrame):
        """Check for duplicate records."""
        # Check for duplicate flight IDs within same search
        if 'ranker_id' in df.columns and 'flight_id' in df.columns:
            duplicates = df.groupby('ranker_id')['flight_id'].apply(lambda x: x.duplicated().sum()).sum()
            if duplicates > 0:
                self.issues.append({
                    'type': 'duplicate_flight_in_search',
                    'count': duplicates,
                    'severity': 'high'
                })
        
        # Check for completely duplicate rows
        complete_dupes = df.duplicated().sum()
        if complete_dupes > 0:
            self.issues.append({
                'type': 'complete_duplicate_rows',
                'count': complete_dupes,
                'severity': 'high'
            })
    
    def _check_invalid_prices(self, df: pd.DataFrame):
        """Check for invalid price values."""
        if 'total_price' in df.columns:
            # Negative prices
            negative = (df['total_price'] < 0).sum()
            if negative > 0:
                self.issues.append({
                    'type': 'negative_price',
                    'count': negative,
                    'severity': 'high'
                })
            
            # Zero prices
            zero = (df['total_price'] == 0).sum()
            if zero > 0:
                self.issues.append({
                    'type': 'zero_price',
                    'count': zero,
                    'severity': 'medium'
                })
            
            # Extreme outliers (> 10x median)
            median_price = df['total_price'].median()
            extreme = (df['total_price'] > median_price * 10).sum()
            if extreme > 0:
                self.stats['extreme_price_outliers'] = extreme
    
    def _check_invalid_durations(self, df: pd.DataFrame):
        """Check for invalid flight durations."""
        if 'duration' in df.columns:
            # Try to parse duration strings (format: "HH:MM:SS")
            try:
                durations = pd.to_timedelta(df['duration'], errors='coerce')
                invalid = durations.isnull().sum()
                
                if invalid > 0:
                    self.issues.append({
                        'type': 'invalid_duration_format',
                        'count': invalid,
                        'severity': 'medium'
                    })
                
                # Check for impossible durations (< 30 min or > 24 hours)
                valid_durations = durations[durations.notna()]
                too_short = (valid_durations < pd.Timedelta(minutes=30)).sum()
                too_long = (valid_durations > pd.Timedelta(hours=24)).sum()
                
                if too_short > 0:
                    self.stats['duration_too_short'] = too_short
                if too_long > 0:
                    self.stats['duration_too_long'] = too_long
            
            except Exception as e:
                self.issues.append({
                    'type': 'duration_parsing_error',
                    'error': str(e),
                    'severity': 'medium'
                })
    
    def _check_missing_airlines(self, df: pd.DataFrame):
        """Check for missing airline information."""
        if 'validating_carrier' in df.columns:
            missing = df['validating_carrier'].isnull().sum()
            if missing > 0:
                self.issues.append({
                    'type': 'missing_airline',
                    'count': missing,
                    'percentage': missing / len(df) * 100,
                    'severity': 'medium'
                })
    
    def _check_corrupted_records(self, df: pd.DataFrame):
        """Check for corrupted or incomplete records."""
        # Records with all null values in key columns
        key_columns = [col for col in df.columns if col not in ['raw_flight']]
        all_null = df[key_columns].isnull().all(axis=1).sum()
        
        if all_null > 0:
            self.issues.append({
                'type': 'all_null_record',
                'count': all_null,
                'severity': 'high'
            })
    
    def print_report(self):
        """Print validation report."""
        print("="*80)
        print("DATA VALIDATION REPORT")
        print("="*80)
        
        if not self.issues:
            print("✓ No critical issues found!")
        else:
            print(f"\n⚠ Found {len(self.issues)} issues:\n")
            for issue in self.issues:
                severity = issue.get('severity', 'info').upper()
                issue_type = issue.get('type', 'unknown')
                print(f"  [{severity}] {issue_type}")
                for key, value in issue.items():
                    if key not in ['type', 'severity']:
                        print(f"    - {key}: {value}")
        
        if self.stats:
            print(f"\nAdditional Statistics:")
            for key, value in self.stats.items():
                print(f"  - {key}: {value}")
        
        print("\n" + "="*80)


def validate_flight_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Validate and clean flight data.
    
    Args:
        df: Raw flight DataFrame
        
    Returns:
        Tuple of (cleaned_df, validation_report)
    """
    validator = FlightDataValidator()
    report = validator.validate(df)
    validator.print_report()
    
    # Remove records with critical issues
    cleaned_df = df.copy()
    
    # Remove complete duplicates
    cleaned_df = cleaned_df.drop_duplicates()
    
    # Remove records with all null values in key columns
    key_columns = [col for col in cleaned_df.columns if col not in ['raw_flight']]
    cleaned_df = cleaned_df.dropna(subset=key_columns, how='all')
    
    # Remove records with negative prices
    if 'total_price' in cleaned_df.columns:
        cleaned_df = cleaned_df[cleaned_df['total_price'] >= 0]
    
    print(f"\nCleaned: {len(df)} → {len(cleaned_df)} records")
    print(f"Removed: {len(df) - len(cleaned_df)} records ({(len(df) - len(cleaned_df)) / len(df) * 100:.2f}%)")
    
    return cleaned_df, report
