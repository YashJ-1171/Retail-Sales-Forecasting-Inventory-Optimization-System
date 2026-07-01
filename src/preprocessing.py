"""
src/preprocessing.py

Data Preprocessing & Feature Engineering Module.
Cleans raw sales records, handles anomalies, extracts temporal attributes,
and builds lag & rolling features essential for machine learning time-series forecasting.
"""

import pandas as pd
import numpy as np

def load_and_clean_data(filepath="data/retail_sales_simulation.csv"):
    """
    Loads raw CSV dataset, inspects schema, parses datetime, and checks for missing values.
    """
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by=['store_id', 'sku_id', 'date']).reset_index(drop=True)
    
    # Fill missing or NaN values if present
    if df.isnull().sum().sum() > 0:
        df = df.fillna({
            'units_sold': 0,
            'is_promo': 0,
            'promo_discount': 0.0
        })
    return df

def engineer_features(df):
    """
    Extracts time features, lag variables, and rolling statistical features
    for demand forecasting.
    """
    df = df.copy()
    
    # 1. Temporal / Calendar Features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_name'] = df['date'].dt.day_name()
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['day_of_month'] = df['date'].dt.day
    df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 4 else 0)
    df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
    
    # 2. Grouped Lag Features (7-day, 14-day lag of units sold)
    # We group by store and sku to ensure lags don't cross product boundaries
    df['lag_7'] = df.groupby(['store_id', 'sku_id'])['units_sold'].shift(7)
    df['lag_14'] = df.groupby(['store_id', 'sku_id'])['units_sold'].shift(14)
    df['lag_21'] = df.groupby(['store_id', 'sku_id'])['units_sold'].shift(21)
    
    # 3. Rolling Window Aggregations (7-day and 14-day rolling mean & standard deviation)
    # Shift by 1 first so we don't leak target variable (data leakage prevention)
    shifted_target = df.groupby(['store_id', 'sku_id'])['units_sold'].shift(1)
    
    df['rolling_mean_7'] = shifted_target.groupby([df['store_id'], df['sku_id']]).transform(lambda x: x.rolling(window=7, min_periods=1).mean())
    df['rolling_std_7'] = shifted_target.groupby([df['store_id'], df['sku_id']]).transform(lambda x: x.rolling(window=7, min_periods=1).std()).fillna(0)
    df['rolling_mean_14'] = shifted_target.groupby([df['store_id'], df['sku_id']]).transform(lambda x: x.rolling(window=14, min_periods=1).mean())
    
    # Drop initial rows where 21-day lag is NaN to ensure clean ML training
    df_clean = df.dropna().reset_index(drop=True)
    return df_clean

if __name__ == "__main__":
    raw_df = load_and_clean_data()
    processed_df = engineer_features(raw_df)
    print(f"[SUCCESS] Preprocessed dataset shape after feature engineering: {processed_df.shape}")
