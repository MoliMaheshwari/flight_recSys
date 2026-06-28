"""
Check actual data structure
"""

import pandas as pd
import json

print("Loading data...")
train_df = pd.read_parquet('dataset/train.parquet')

print(f"\nDataset shape: {train_df.shape}")
print(f"\nColumn names:")
for i, col in enumerate(train_df.columns):
    print(f"  {i}: {col}")

print(f"\nFirst row columns and types:")
first_row = train_df.iloc[0]
for col in train_df.columns:
    val = first_row[col]
    print(f"  {col}: {type(val).__name__}")
    
    # If it's a dict or has nested structure, show keys
    if isinstance(val, dict):
        print(f"    Keys: {list(val.keys())[:5]}...")
    elif isinstance(val, str) and val.startswith('{'):
        try:
            parsed = json.loads(val)
            print(f"    JSON keys: {list(parsed.keys())[:5]}...")
        except:
            print(f"    (JSON parsing failed)")

print(f"\nFirst row sample values:")
for col in train_df.columns[:3]:
    val = first_row[col]
    if isinstance(val, dict):
        print(f"\n{col}:")
        print(f"  {val}")
    elif isinstance(val, str) and len(val) < 200:
        print(f"{col}: {val}")
    else:
        print(f"{col}: {type(val).__name__} (length: {len(str(val))})")
