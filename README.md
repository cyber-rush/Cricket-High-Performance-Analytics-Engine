# 🏏 Integrated Cricket Performance & Injury Risk Analytics System

## 📌 Overview

This project presents an integrated high-performance analytics framework designed for elite cricket environments.  

It combines:

- 📈 Pre-match performance prediction  
- 🏃 Workload monitoring (ACWR modelling)  
- ⚕️ Injury risk prediction  
- 🚦 Risk zoning (Safe / Underload / High Risk)  
- 🎯 Decision-support recommendation engine  

The goal is to balance player performance optimization with workload-based injury prevention.

---

## 🧠 Problem Statement

Elite cricket tournaments involve:

- Dense match scheduling  
- High physical workload  
- Performance volatility  
- Injury risk due to load spikes  

Coaching and high-performance units require data-driven decision support to:

- Predict high-impact performances  
- Monitor fatigue and workload  
- Optimize player rotation  

This system addresses those needs.

---

## ⚙️ System Architecture

Ball-Level IPL Data
↓
Match-Level Aggregation
↓
Rolling Form Features
↓
Performance Prediction Model (50+ Runs)
↓
Workload Modelling (Match Load, Acute, Chronic)
↓
ACWR Calculation
↓
Injury Risk Prediction Model
↓
Risk Zoning
↓
Decision-Support Recommendation Engine



---

## 📈 Performance Prediction Model

**Objective:** Predict probability of scoring 50+ runs before match.

### Features Used:
- Rolling average runs (last 3 matches)
- Rolling strike rate
- Rolling 30+ consistency
- Rolling dismissal rate
- Workload indicators

### Performance:
- ROC-AUC: ~0.97
- Class 1 Precision: 0.81
- Class 1 Recall: 0.60

The model strictly uses pre-match features to prevent data leakage.

---

## 🏃 Workload Monitoring Framework

A workload proxy is computed using:

- Balls faced
- Strike rate intensity

### Acute Load
Short-term workload (last 2 matches)

### Chronic Load
Long-term workload (last 5 matches)

### ACWR (Acute:Chronic Workload Ratio)


Interpretation:
- < 0.8 → Underload
- 0.8 – 1.3 → Safe Zone
- > 1.3 → High Risk

---

## ⚕️ Injury Risk Prediction Model

A probabilistic injury risk model was built using:

- Match load
- Acute load
- Chronic load
- Rolling dismissal rate

### Performance:
- ROC-AUC: ~0.64

This reflects realistic difficulty of injury prediction without physiological data.

---

## 🚦 Risk Zoning

Players are categorized into:

- 🟢 Safe Zone
- 🟡 Underload
- 🔴 High Risk

This allows structured workload monitoring aligned with sports science protocols.

---

## 🎯 Decision-Support Engine

The final layer integrates:

- Performance probability
- Injury probability
- Risk zone

### Sample Output:

| Player | 50+ Probability | Injury Risk | Risk Zone | Recommendation |
|--------|------------------|-------------|-----------|----------------|
| Player A | 0.62 | 0.21 | Safe | Play |
| Player B | 0.48 | 0.68 | High Risk | Consider Rest |
| Player C | 0.31 | 0.34 | Safe | Monitor Workload |

This provides actionable intelligence for:

- Selection decisions  
- Rotation planning  
- High-performance management  

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Feature Engineering
- Workload Modelling
- ACWR Framework

---

## 🚀 Future Enhancements

- Integration with GPS tracking data  
- HRV & physiological recovery metrics  
- Bowling workload modelling  
- Time-series forecasting (LSTM)  
- Bayesian injury risk modelling  

---

## 📌 Key Takeaway

This project demonstrates how cricket analytics can move beyond traditional statistics toward an integrated high-performance decision-support system combining:

✔ Predictive modelling  
✔ Workload monitoring  
✔ Injury risk estimation  
✔ Tactical recommendation generation  

---

## 👤 Author

Ujjawal Joshi  
Full-Stack Developer | Sports Analytics Enthusiast  