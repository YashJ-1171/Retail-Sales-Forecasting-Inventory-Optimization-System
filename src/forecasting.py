"""
src/forecasting.py

Machine Learning Sales Forecasting Module.
Trains a supervised machine learning model (Random Forest Regressor) to predict daily unit sales
based on calendar features, promotional discounts, lag variables, and rolling statistics.
Evaluates model performance using RMSE, MAE, and R-squared.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def prepare_model_inputs(df):
    """
    Selects features and encodes categorical variables for model training.
    """
    feature_cols = [
        'unit_price', 'is_promo', 'promo_discount',
        'day_of_week', 'month', 'quarter', 'day_of_month',
        'is_weekend', 'is_month_end',
        'lag_7', 'lag_14', 'lag_21',
        'rolling_mean_7', 'rolling_std_7', 'rolling_mean_14'
    ]
    
    # One-hot encode store_id and sku_id
    categorical_cols = ['store_id', 'sku_id']
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
    
    # Collect all model features (numeric + dummy encoded)
    encoded_feature_cols = feature_cols + [col for col in df_encoded.columns if col.startswith('store_id_') or col.startswith('sku_id_')]
    
    X = df_encoded[encoded_feature_cols]
    y = df_encoded['units_sold']
    
    return X, y, encoded_feature_cols, df_encoded

def train_forecasting_model(df, model_path="models/sales_forecaster.pkl"):
    """
    Splits time-series data chronologically (train on past 80%, test on recent 20%),
    trains Random Forest Regressor, evaluates accuracy, and exports trained model.
    """
    X, y, feature_names, df_encoded = prepare_model_inputs(df)
    
    # Chronological train-test split (never use random split for time series!)
    split_idx = int(len(df_encoded) * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"[DATA] Training Set: {len(X_train):,} samples | Testing Set: {len(X_test):,} samples")
    
    # Train Random Forest Regressor
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    # Evaluate predictions
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"[EVAL] Model Evaluation Metrics:")
    print(f"   - RMSE (Root Mean Squared Error): {rmse:.2f} units")
    print(f"   - MAE (Mean Absolute Error):      {mae:.2f} units")
    print(f"   - R² Score:                       {r2:.4f}")
    
    # Save predictions back to test dataframe for visual comparison
    test_results = df.iloc[split_idx:].copy()
    test_results['predicted_sales'] = np.round(y_pred).astype(int)
    
    # Export trained artifact
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({"model": model, "features": feature_names}, model_path)
    print(f"[SUCCESS] Trained model exported successfully to '{model_path}'")
    
    return model, test_results, {"rmse": rmse, "mae": mae, "r2": r2}

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data, engineer_features
    df = engineer_features(load_and_clean_data())
    model, results, metrics = train_forecasting_model(df)
