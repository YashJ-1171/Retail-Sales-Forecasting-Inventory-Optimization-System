"""
src/inventory_optimizer.py

Scientific Inventory Optimization & Replenishment Module.
Translates machine learning demand forecasts into supply chain replenishment decisions:
- Safety Stock (SS) calculation using 95% Service Level (Z = 1.65)
- Reorder Point (ROP) calculation
- Economic Order Quantity (EOQ) optimization
- Actionable stock replenishment recommendations
"""

import os
import numpy as np
import pandas as pd

def optimize_inventory(forecast_df, z_score=1.65, order_cost_per_order=50.0, holding_cost_pct=0.20):
    """
    Computes optimal inventory policies for each Store-SKU combination based on forecasted demand.
    
    Parameters:
    - forecast_df: DataFrame containing historical and predicted daily demand along with lead times and current stock.
    - z_score: Service level Z-score (1.65 corresponds to a 95% stockout-free probability).
    - order_cost_per_order (S): Fixed cost incurred every time a purchase order is placed ($50).
    - holding_cost_pct (H): Annual inventory holding cost as a percentage of unit cost (20%).
    """
    print("[CALC] Running Supply Chain Inventory Optimization Calculations...")
    
    # Calculate daily forecasted demand summary per Store-SKU over the recent period
    summary = forecast_df.groupby(['store_id', 'store_name', 'sku_id', 'product_name', 'category']).agg(
        avg_daily_demand=('predicted_sales', 'mean'),
        std_daily_demand=('predicted_sales', 'std'),
        current_stock=('stock_level', 'last'),
        lead_time_days=('lead_time_days', 'first'),
        unit_cost=('unit_cost', 'first'),
        unit_price=('unit_price', 'first')
    ).reset_index()
    
    # Fill standard deviation for items with low variance
    summary['std_daily_demand'] = summary['std_daily_demand'].fillna(1.0).clip(lower=0.5)
    
    # 1. Lead Time Demand (LTD) = Expected demand during vendor lead time
    summary['lead_time_demand'] = np.round(summary['avg_daily_demand'] * summary['lead_time_days'], 1)
    
    # 2. Safety Stock (SS) = Buffer stock for demand volatility during lead time
    # Formula: SS = Z * Std_Dev_Daily * sqrt(Lead_Time)
    summary['safety_stock'] = np.ceil(
        z_score * summary['std_daily_demand'] * np.sqrt(summary['lead_time_days'])
    ).astype(int)
    
    # 3. Reorder Point (ROP) = Threshold inventory level triggering a new order
    # Formula: ROP = Lead Time Demand + Safety Stock
    summary['reorder_point'] = np.ceil(summary['lead_time_demand'] + summary['safety_stock']).astype(int)
    
    # 4. Economic Order Quantity (EOQ) = Cost-minimizing order lot size
    # Annual Demand D = Daily Demand * 365
    annual_demand = summary['avg_daily_demand'] * 365
    annual_holding_cost = summary['unit_cost'] * holding_cost_pct
    
    # Formula: EOQ = sqrt( (2 * D * S) / H )
    eoq = np.sqrt((2 * annual_demand * order_cost_per_order) / annual_holding_cost)
    summary['optimal_order_quantity_eoq'] = np.ceil(eoq).astype(int)
    
    # 5. Actionable Inventory Recommendation Decision Logic
    def determine_action(row):
        stock = row['current_stock']
        rop = row['reorder_point']
        ss = row['safety_stock']
        
        if stock <= ss:
            return "[CRITICAL] STOCKOUT RISK (Emergency Reorder)"
        elif stock <= rop:
            return "[REORDER] REORDER NOW (Order EOQ Units)"
        elif stock > (rop * 2.5):
            return "[OVERSTOCK] OVERSTOCKED (Reduce Ordering / Run Promo)"
        else:
            return "[OPTIMAL] OPTIMAL STOCK (Monitor Demand)"
            
    summary['inventory_status'] = summary.apply(determine_action, axis=1)
    
    # Calculate recommended restock quantity
    summary['recommended_reorder_units'] = summary.apply(
        lambda row: row['optimal_order_quantity_eoq'] if row['current_stock'] <= row['reorder_point'] else 0,
        axis=1
    )
    
    # Sort by inventory risk (Critical first)
    status_priority = {
        "[CRITICAL] STOCKOUT RISK (Emergency Reorder)": 1,
        "[REORDER] REORDER NOW (Order EOQ Units)": 2,
        "[OPTIMAL] OPTIMAL STOCK (Monitor Demand)": 3,
        "[OVERSTOCK] OVERSTOCKED (Reduce Ordering / Run Promo)": 4
    }
    summary['priority_rank'] = summary['inventory_status'].map(status_priority)
    summary = summary.sort_values(by=['priority_rank', 'store_id', 'sku_id']).drop(columns=['priority_rank'])
    
    # Ensure outputs folder exists and save report
    os.makedirs("outputs", exist_ok=True)
    out_file = "outputs/inventory_recommendations.csv"
    summary.to_csv(out_file, index=False)
    print(f"[SUCCESS] Inventory recommendations exported to '{out_file}'")
    
    return summary

if __name__ == "__main__":
    from src.preprocessing import load_and_clean_data, engineer_features
    from src.forecasting import train_forecasting_model
    df = engineer_features(load_and_clean_data())
    _, test_results, _ = train_forecasting_model(df)
    inventory_report = optimize_inventory(test_results)
    print("\n--- Top 5 Inventory Action Items ---")
    print(inventory_report[['store_name', 'product_name', 'current_stock', 'reorder_point', 'inventory_status']].head())
