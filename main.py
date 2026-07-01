"""
main.py

End-to-End Orchestration Pipeline for Retail Sales Forecasting & Inventory Optimization System.
Executes data generation -> cleaning -> feature engineering -> ML model training ->
demand forecasting -> inventory policy optimization -> visual report generation.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_generator import generate_retail_data
from src.preprocessing import load_and_clean_data, engineer_features
from src.forecasting import train_forecasting_model
from src.inventory_optimizer import optimize_inventory

# Set visual styling for charts
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams['font.family'] = 'sans-serif'

def generate_visual_reports(test_results, inventory_report):
    """
    Creates high-resolution executive charts for proof of work on GitHub.
    """
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("images", exist_ok=True)
    
    # 1. Actual vs Predicted Demand Comparison Chart
    plt.figure(figsize=(14, 6))
    sample_item = test_results[(test_results['store_id'] == 'STR_101') & (test_results['sku_id'] == 'SKU_001')].tail(60)
    
    plt.plot(sample_item['date'], sample_item['units_sold'], label='Actual Sales Demand', color='#1f77b4', linewidth=2, marker='o', markersize=4)
    plt.plot(sample_item['date'], sample_item['predicted_sales'], label='ML Forecasted Demand', color='#ff7f0e', linewidth=2, linestyle='--', marker='s', markersize=4)
    
    plt.title('Retail Demand Forecasting: Actual vs Predicted Daily Sales (Downtown Hypermarket - Organic Whole Milk)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Daily Units Sold', fontsize=12)
    plt.legend(frameon=True, facecolor='white', framealpha=0.9)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('outputs/actual_vs_predicted_forecast.png', dpi=300)
    plt.savefig('images/actual_vs_predicted_forecast.png', dpi=300)
    plt.close()
    
    # 2. Category-wise Revenue & Profit Chart
    plt.figure(figsize=(12, 6))
    cat_summary = test_results.groupby('category')[['revenue', 'profit']].sum().reset_index()
    
    x = range(len(cat_summary))
    width = 0.35
    plt.bar([p - width/2 for p in x], cat_summary['revenue'], width=width, label='Total Revenue ($)', color='#2ca02c')
    plt.bar([p + width/2 for p in x], cat_summary['profit'], width=width, label='Net Profit ($)', color='#1f77b4')
    
    plt.title('Category-Wise Financial Performance (Test Period)', fontsize=14, fontweight='bold', pad=15)
    plt.xticks(ticks=x, labels=cat_summary['category'], fontsize=11)
    plt.ylabel('Amount in USD ($)', fontsize=12)
    plt.legend(frameon=True, facecolor='white')
    plt.tight_layout()
    plt.savefig('outputs/category_financials.png', dpi=300)
    plt.savefig('images/category_financials.png', dpi=300)
    plt.close()
    
    # 3. Inventory Health Distribution Chart
    plt.figure(figsize=(10, 5))
    status_counts = inventory_report['inventory_status'].value_counts()
    colors = ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']
    
    plt.barh(status_counts.index, status_counts.values, color=colors[:len(status_counts)])
    plt.title('Store-SKU Inventory Policy Health Distribution', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Number of Store-SKU Combinations', fontsize=12)
    plt.tight_layout()
    plt.savefig('outputs/inventory_health_distribution.png', dpi=300)
    plt.savefig('images/inventory_health_distribution.png', dpi=300)
    plt.close()
    
    print("[REPORT] Executive proof-of-work charts generated in 'outputs/' and 'images/' directories.")

def main():
    print("=" * 75)
    print("[START] STARTING RETAIL SALES FORECASTING & INVENTORY OPTIMIZATION SYSTEM")
    print("=" * 75)
    
    # Step 1: Data Simulation / Loading
    print("\n[PHASE 1] Generating Virtual Retail Data Simulation...")
    generate_retail_data()
    
    # Step 2: Preprocessing & Feature Engineering
    print("\n[PHASE 2] Executing Preprocessing & Feature Engineering...")
    raw_df = load_and_clean_data()
    processed_df = engineer_features(raw_df)
    
    # Step 3: Machine Learning Model Training
    print("\n[PHASE 3] Training Machine Learning Sales Forecaster...")
    model, test_results, metrics = train_forecasting_model(processed_df)
    
    # Step 4: Supply Chain Inventory Optimization
    print("\n[PHASE 4] Optimizing Inventory & Generating Replenishment Alerts...")
    inventory_report = optimize_inventory(test_results)
    
    # Step 5: Visual Reporting & Proof Generation
    print("\n[PHASE 5] Generating Executive Visual Reports & Proof Assets...")
    generate_visual_reports(test_results, inventory_report)
    
    print("\n" + "=" * 75)
    print("[DONE] PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 75)
    print("\nKey Outputs Ready for Review & GitHub Portfolio:")
    print("  [DATA] Data:                  data/retail_sales_simulation.csv")
    print("  [MODEL] Trained ML Model:     models/sales_forecaster.pkl")
    print("  [TABLE] Inventory Report:     outputs/inventory_recommendations.csv")
    print("  [CHART] Proof Charts:         images/actual_vs_predicted_forecast.png")
    print("                                images/category_financials.png")
    print("                                images/inventory_health_distribution.png")

if __name__ == "__main__":
    main()
