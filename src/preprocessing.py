"""
Phase 3: Data Cleaning & Preprocessing

The parquet files are already flat (one row = one flight option).
This module selects, renames, and cleans the relevant columns for
feature engineering and model training.
"""

import pandas as pd
import numpy as np
from typing import Tuple

from src.utils import parse_duration

# ── Column selection ────────────────────────────────────────────────────────────
# Maps raw parquet column names → clean internal names
RAW_TO_CLEAN = {
    "ranker_id":                                      "ranker_id",
    "Id":                                             "flight_id",
    "profileId":                                      "profile_id",
    "isVip":                                          "is_vip",
    "frequentFlyer":                                  "frequent_flyer",
    "nationality":                                    "nationality",
    "companyID":                                      "company_id",
    "corporateTariffCode":                            "corporate_tariff",
    "sex":                                            "sex",
    "bySelf":                                         "by_self",
    "isAccess3D":                                     "is_access_3d",
    "searchRoute":                                    "search_route",
    "totalPrice":                                     "total_price",
    "taxes":                                          "taxes",
    "selected":                                       "selected",
    # Leg 0 (outbound)
    "legs0_departureAt":                              "departure_at",
    "legs0_arrivalAt":                                "arrival_at",
    "legs0_duration":                                 "duration_raw",
    # First segment of leg 0
    "legs0_segments0_cabinClass":                     "cabin_class",
    "legs0_segments0_departureFrom_airport_iata":     "origin",
    "legs0_segments0_arrivalTo_airport_iata":         "destination",
    "legs0_segments0_marketingCarrier_code":          "airline",
    "legs0_segments0_operatingCarrier_code":          "operating_carrier",
    "legs0_segments0_flightNumber":                   "flight_number",
    "legs0_segments0_duration":                       "seg0_duration_raw",
    "legs0_segments0_seatsAvailable":                 "seats_available",
    "legs0_segments0_baggageAllowance_quantity":      "baggage_quantity",
    "legs0_segments0_baggageAllowance_weightMeasurementType": "baggage_type",
}


class FlightDataPreprocessor:
    """Selects, renames, and cleans flat parquet flight data."""

    def __init__(self):
        self.processed_data: pd.DataFrame | None = None

    def preprocess(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """
        Full preprocessing pipeline.

        Args:
            raw_df: Raw DataFrame loaded from parquet.

        Returns:
            Clean DataFrame ready for feature engineering.
        """
        df = self._select_and_rename(raw_df)
        df = self._parse_datetimes(df)
        df = self._parse_durations(df)
        df = self._derive_columns(df)
        df = self._standardize_categoricals(df)
        df = self._fill_missing(df)
        self.processed_data = df
        return df

    # ── Private helpers ──────────────────────────────────────────────────────────

    def _select_and_rename(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        avail = {k: v for k, v in RAW_TO_CLEAN.items() if k in raw_df.columns}
        return raw_df[list(avail.keys())].copy().rename(columns=avail)

    def _parse_datetimes(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ("departure_at", "arrival_at"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        return df

    def _parse_durations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert HH:MM:SS duration strings to integer minutes."""
        for raw_col, out_col in [("duration_raw", "duration_min"), ("seg0_duration_raw", "seg0_duration_min")]:
            if raw_col in df.columns:
                df[out_col] = df[raw_col].apply(parse_duration)
                df.drop(columns=[raw_col], inplace=True)
        return df

    def _derive_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive simple columns that don't require group context."""
        # Round-trip: searchRoute like "MOWAMD/AMDMOW"
        if "search_route" in df.columns:
            df["is_round_trip"] = (
                df["search_route"].str.contains("/", na=False)
                & df["search_route"].apply(lambda x: len(str(x).split("/")) == 2 if pd.notna(x) else False)
            ).astype(int)

        # Number of stops: count non-null higher-segment flight numbers in raw df
        # (already derived in EDA; here we compute from leg segment columns if present)
        # Falls back to 0 if segment 1 info not in df
        if "num_stops" not in df.columns:
            df["num_stops"] = 0

        # Tax percentage
        if "total_price" in df.columns and "taxes" in df.columns:
            df["tax_pct"] = (df["taxes"] / df["total_price"].replace(0, np.nan) * 100).fillna(0).clip(0, 100)

        return df

    def _standardize_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        if "airline" in df.columns:
            df["airline"] = df["airline"].str.upper().fillna("UNKNOWN")
        if "operating_carrier" in df.columns:
            df["operating_carrier"] = df["operating_carrier"].str.upper().fillna("UNKNOWN")
        if "frequent_flyer" in df.columns:
            df["frequent_flyer"] = df["frequent_flyer"].fillna("NONE")
        return df

    def _fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        num_fill = {"total_price": 0.0, "taxes": 0.0, "duration_min": 0.0,
                    "cabin_class": 1.0, "seats_available": 0.0, "baggage_quantity": 0.0}
        for col, val in num_fill.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

        int_fill = {"company_id": -1, "nationality": -1, "corporate_tariff": -1}
        for col, val in int_fill.items():
            if col in df.columns:
                df[col] = df[col].fillna(val)

        bool_cols = ["is_vip", "by_self", "sex", "is_access_3d"]
        for col in bool_cols:
            if col in df.columns:
                df[col] = df[col].fillna(False).astype(bool)

        return df

    def print_summary(self):
        """Print a concise preprocessing summary."""
        if self.processed_data is None:
            print("No data processed yet.")
            return
        df = self.processed_data
        print("=" * 60)
        print("PREPROCESSING SUMMARY")
        print("=" * 60)
        print(f"Shape        : {df.shape}")
        print(f"Memory       : {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing):
            print(f"Missing cols :\n{missing}")
        else:
            print("Missing      : none")
        print("=" * 60)


def preprocess_flights(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convenience wrapper: preprocess raw parquet DataFrame.

    Args:
        raw_df: DataFrame loaded with pd.read_parquet().

    Returns:
        Clean DataFrame ready for feature engineering.
    """
    pp = FlightDataPreprocessor()
    df = pp.preprocess(raw_df)
    pp.print_summary()
    return df
