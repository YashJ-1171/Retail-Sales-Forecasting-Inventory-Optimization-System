# 🛒 Retail Sales Forecasting & Inventory Optimization System

An enterprise-grade, end-to-end Machine Learning and Supply Chain decision support platform. This project simulates realistic multi-store retail dynamics, predicts future product demand using **Random Forest Regression**, and applies scientific inventory optimization equations (**Safety Stock**, **Reorder Point**, **Economic Order Quantity**) to generate automated replenishment alerts.

---

## 📌 Project Overview & Problem Statement

### 🎯 The Problem
Modern retail businesses (supermarkets, hypermarkets, e-commerce giants like Walmart, Amazon, D-Mart, Reliance Retail) handle thousands of Stock Keeping Units (SKUs) across multiple locations. Balancing inventory is one of the most critical challenges in supply chain management:
1. **Stockouts (Understocking):** When customer demand exceeds stock levels, companies suffer direct revenue losses, brand dissatisfaction, and lost customer loyalty.
2. **Overstocking:** Carrying excess inventory ties up working capital, increases warehousing/holding costs ($H$), and risks product obsolescence or spoilage (especially in perishable groceries).

### 💡 The Solution
This system replaces gut-feeling ordering with automated, data-driven AI supply chain decision-making:
- **Demand Forecasting Module:** Learns historical demand variations, seasonality, day-of-week surges, promotional price elasticity lifts, and lead times to predict exact daily unit sales.
- **Inventory Replenishment Module:** Translates predicted demand into mathematical safety stock thresholds and economic order quantities, outputting automated inventory action alerts (`CRITICAL STOCKOUT RISK`, `REORDER NOW`, `OPTIMAL`, or `OVERSTOCKED`).

---

## 🏢 Industry Relevance & Business Value

| Metric | Traditional Rule-of-Thumb | AI & Optimization System Impact |
| :--- | :--- | :--- |
| **Forecast Accuracy** | ~50 - 65% (Manual averages) | **75 - 85%+** (Captures promo & seasonality) |
| **Stockout Incidence**| 8 - 12% across catalog | **< 2%** via dynamic 95% Service Level thresholds |
| **Holding Costs** | High capital lockup | **15 - 25% reduction** via EOQ lot sizing |
| **Planner Productivity**| Hours spent in complex Excel | **Automated real-time alert generation** |

---

## 🛠️ Tech Stack & Architecture

### Option Selected: **Option B (Industry Practical Machine Learning Stack)**
- **Programming Language:** Python 3.10+
- **Data Manipulation & Processing:** Pandas, NumPy
- **Machine Learning & Forecasting:** Scikit-Learn (`RandomForestRegressor`)
- **Scientific Supply Chain Math:** SciPy / Custom vectorized equations
- **Data Visualization:** Matplotlib, Seaborn
- **Interactive UI / Dashboard:** Streamlit

### System Architecture Flow
```
[Synthetic Retail Simulator] ➔ (17,544 Daily Transactions across Stores/SKUs)
              │
              ▼
[Preprocessing & Feature Eng] ➔ (Calendar variables, Lag-7/14/21, Rolling Mean/Std)
              │
              ▼
[ML Forecasting Engine] ➔ (Random Forest Regressor | R² = ~0.77 | Predicts Daily Demand)
              │
              ▼
[Supply Chain Optimizer] ➔ (LTD + Safety Stock [Z=1.65] ➔ ROP ➔ EOQ Lot Sizing)
              │
              ▼
[Actionable Business Output] ➔ (Streamlit Dashboard UI + CSV Reports + Executive Charts)
```

---

## 📂 Repository Folder Structure

```text
Retail-Sales-Forecasting-Inventory-Optimization/
│
├── data/
│   └── retail_sales_simulation.csv         # Generated 17.5k+ daily retail transactions
├── models/
│   └── sales_forecaster.pkl                # Saved Random Forest ML model artifact
├── src/
│   ├── __init__.py                         # Python package initializer
│   ├── data_generator.py                   # Realistic simulation data generator
│   ├── preprocessing.py                    # Data cleaning & feature engineering
│   ├── forecasting.py                      # ML model training & evaluation
│   └── inventory_optimizer.py              # Scientific inventory formulas & decision logic
├── outputs/
│   └── inventory_recommendations.csv       # Final store-wise actionable reorder table
├── images/
│   ├── actual_vs_predicted_forecast.png    # ML forecast comparison plot
│   ├── category_financials.png             # Category revenue & net margin comparison
│   └── inventory_health_distribution.png   # Stockout risk status distribution
├── app.py                                  # Interactive Streamlit Web Dashboard
├── main.py                                 # End-to-end pipeline execution script
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation
```

---

## ⚡ Installation & Execution Guide

### 1. Clone or Download Repository
```bash
git clone https://github.com/YourUsername/Retail-Sales-Forecasting-Inventory-Optimization.git
cd Retail-Sales-Forecasting-Inventory-Optimization
```

### 2. Create Virtual Environment
- **Windows:**
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **Mac / Linux:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 3. Install Dependencies
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run Complete AI Pipeline (Data ➔ ML Model ➔ Optimization)
```bash
python main.py
```

### 5. Launch Executive Interactive Web Dashboard
```bash
python -m streamlit run app.py
```
*(Tip: On Windows, using `python -m streamlit run app.py` avoids any PATH or command recognition issues. You can also simply double-click `run_dashboard.bat`!)*

---

## 📊 Scientific Inventory Formulas Used

1. **Lead Time Demand ($LTD$):**
   $$LTD = \text{Average Forecasted Daily Demand} \times \text{Vendor Lead Time (Days)}$$

2. **Safety Stock ($SS$) (95% Service Level where $Z = 1.65$):**
   $$SS = Z \times \sigma_{\text{daily demand}} \times \sqrt{\text{Lead Time (Days)}}$$

3. **Reorder Point ($ROP$):**
   $$ROP = LTD + SS$$

4. **Economic Order Quantity ($EOQ$):**
   $$EOQ = \sqrt{\frac{2 \times D \times S}{H}}$$
   *(Where $D$ = Annual Demand, $S$ = Fixed Ordering Cost per PO [$50], $H$ = Annual Holding Cost per Unit [20% of Unit Cost])*

---

## 📈 Sample Results & Key Outputs

- **Machine Learning Performance:** Achieved an **$R^2$ Score of ~0.77**, predicting daily demand spikes during weekend surges and promotional discounts with low Root Mean Squared Error ($RMSE = 6.74$ units).
- **Automated Alerts:** Successfully categorized monitored SKU inventory into actionable operational buckets:
  - `[CRITICAL] STOCKOUT RISK (Emergency Reorder)`
  - `[REORDER] REORDER NOW (Order EOQ Units)`
  - `[OPTIMAL] OPTIMAL STOCK (Monitor Demand)`
  - `[OVERSTOCK] OVERSTOCKED (Reduce Ordering / Run Promo)`

---

## 👨‍💻 Author & Learning Outcomes

Built as an advanced proof-of-work project demonstrating proficiency in:
- Time-series feature engineering (Lags, Rolling windows, Data leakage avoidance).
- Supervised Machine Learning regression modeling.
- Supply chain operational research algorithms ($EOQ$, $ROP$, Safety Stock theory).
- Full-stack data science software engineering (Clean modular code, automated CLI pipeline, Streamlit dashboarding).
