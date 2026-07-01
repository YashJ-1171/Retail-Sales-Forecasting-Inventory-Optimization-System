"""
src/data_generator.py

Synthetic Retail Sales & Inventory Simulation Dataset Generator.
Simulates daily sales data across multiple stores and categories with realistic
retail characteristics: seasonality, promotional lifts, weekend surges, lead times,
and occasional stockouts.
"""

import os
import numpy as np
import pandas as pd

def generate_retail_data(start_date="2023-01-01", end_date="2024-12-31", output_path="data/retail_sales_simulation.csv"):
    """
    Generates realistic daily retail sales simulation dataset and saves it to CSV.
    """
    np.random.seed(42)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Define product catalog with realistic economics
    products = [
        {"sku_id": "SKU_001", "name": "Organic Whole Milk 1L", "category": "Dairy & Groceries", "base_price": 3.50, "unit_cost": 2.10, "base_demand": 45, "lead_time_days": 2, "std_dev": 8},
        {"sku_id": "SKU_002", "name": "Artisanal Whole Wheat Bread", "category": "Bakery", "base_price": 4.20, "unit_cost": 1.80, "base_demand": 38, "lead_time_days": 1, "std_dev": 6},
        {"sku_id": "SKU_003", "name": "Premium Wireless Earbuds", "category": "Electronics", "base_price": 59.99, "unit_cost": 32.00, "base_demand": 8, "lead_time_days": 10, "std_dev": 3},
        {"sku_id": "SKU_004", "name": "Smart Fitness Band", "category": "Electronics", "base_price": 39.99, "unit_cost": 21.50, "base_demand": 12, "lead_time_days": 12, "std_dev": 4},
        {"sku_id": "SKU_005", "name": "Men's Classic Cotton T-Shirt", "category": "Apparel", "base_price": 14.99, "unit_cost": 6.50, "base_demand": 25, "lead_time_days": 7, "std_dev": 7},
        {"sku_id": "SKU_006", "name": "Women's Running Shoes", "category": "Apparel", "base_price": 79.99, "unit_cost": 42.00, "base_demand": 10, "lead_time_days": 8, "std_dev": 4},
        {"sku_id": "SKU_007", "name": "Herbal Vitamin C Serum 30ml", "category": "Personal Care", "base_price": 18.50, "unit_cost": 7.20, "base_demand": 20, "lead_time_days": 5, "std_dev": 5},
        {"sku_id": "SKU_008", "name": "Hydrating Aloe Vera Gel 200ml", "category": "Personal Care", "base_price": 9.99, "unit_cost": 3.80, "base_demand": 30, "lead_time_days": 4, "std_dev": 6},
    ]
    
    stores = [
        {"store_id": "STR_101", "store_name": "Downtown Hypermarket", "traffic_mult": 1.4},
        {"store_id": "STR_102", "store_name": "Suburban Express", "traffic_mult": 0.9},
        {"store_id": "STR_103", "store_name": "Metro Mall Outlet", "traffic_mult": 1.1}
    ]
    
    data_records = []
    
    for store in stores:
        for prod in products:
            # Track dynamic inventory simulation
            current_stock = int(prod["base_demand"] * store["traffic_mult"] * 7) # start with ~7 days supply
            
            for d in dates:
                day_of_week = d.dayofweek
                month = d.month
                
                # 1. Weekend surge effect (Fri/Sat/Sun boost)
                weekend_mult = 1.35 if day_of_week in [4, 5, 6] else 1.0
                
                # 2. Seasonality effect
                season_mult = 1.0
                if prod["category"] == "Electronics" and month in [11, 12]:
                    season_mult = 1.8  # Holiday shopping season
                elif prod["category"] == "Apparel" and month in [5, 6, 7, 11, 12]:
                    season_mult = 1.4
                elif prod["category"] == "Personal Care" and month in [6, 7, 8]:
                    season_mult = 1.25
                
                # 3. Promotional events (~10% probability)
                is_promo = 1 if np.random.random() < 0.10 else 0
                promo_discount = np.random.choice([0.10, 0.15, 0.20]) if is_promo else 0.0
                promo_mult = 1.0 + (promo_discount * 2.5)  # Price elasticity lift
                
                # Calculate True Demand
                expected_demand = (
                    prod["base_demand"] * 
                    store["traffic_mult"] * 
                    weekend_mult * 
                    season_mult * 
                    promo_mult
                )
                
                # Add random Gaussian noise
                noise = np.random.normal(0, prod["std_dev"] * store["traffic_mult"])
                true_demand = max(0, int(np.round(expected_demand + noise)))
                
                # Simulate Stock-Out Clipping: Actual units sold cannot exceed stock on hand
                units_sold = min(true_demand, current_stock)
                stockout_flag = 1 if true_demand > current_stock else 0
                
                # Update inventory stock
                current_stock -= units_sold
                
                # Simulated replenishment logic (if stock drops below 3 days demand, trigger restock)
                if current_stock < (prod["base_demand"] * store["traffic_mult"] * 3):
                    restock_qty = int(prod["base_demand"] * store["traffic_mult"] * 14)
                    current_stock += restock_qty
                
                # Effective price after promotional discount
                unit_price = round(prod["base_price"] * (1 - promo_discount), 2)
                revenue = round(units_sold * unit_price, 2)
                cost_of_goods = round(units_sold * prod["unit_cost"], 2)
                profit = round(revenue - cost_of_goods, 2)
                
                data_records.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "store_id": store["store_id"],
                    "store_name": store["store_name"],
                    "sku_id": prod["sku_id"],
                    "product_name": prod["name"],
                    "category": prod["category"],
                    "unit_price": unit_price,
                    "unit_cost": prod["unit_cost"],
                    "is_promo": is_promo,
                    "promo_discount": promo_discount,
                    "lead_time_days": prod["lead_time_days"],
                    "units_sold": units_sold,
                    "true_demand": true_demand,
                    "stockout_flag": stockout_flag,
                    "stock_level": current_stock,
                    "revenue": revenue,
                    "profit": profit
                })
                
    df = pd.DataFrame(data_records)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Successfully generated {len(df):,} records of simulation data at '{output_path}'")
    return df

if __name__ == "__main__":
    generate_retail_data()
