# House Price Prediction Analysis (Real-World Analytics - DS3104)

![Sabaragamuwa University of Sri Lanka](https://img.shields.io/badge/University-Sabaragamuwa%20University%20of%20Sri%20Lanka-blue)
![Python](https://img.shields.io/badge/Python-3.8+-green.svg)
![Data Science](https://img.shields.io/badge/Domain-Data%20Science%20%26%20Analytics-orange)

This repository contains the end-to-end data science project focused on predicting real estate property prices using regression models and complexity analysis. The project was completed as part of the **DS3104: Real World Analytics** course module.

**Author:** K.N. Hewawitharana (22CDS0425)  
**Department:** Department of Data Science, Faculty of Computing, Sabaragamuwa University of Sri Lanka.

---

## 📌 Project Overview
The objective of this analysis is to evaluate various machine learning regression algorithms, examine the classical bias-variance trade-off, and derive actionable business insights from real estate features. 

*   **Google Colab Notebook:** [Access Code Here](https://colab.research.google.com/drive/legQO4IfRnx1vhYlGelOnFRXGAGmVdJrJ?usp=sharing)
*   **Dataset Source:** [Kaggle House Price Prediction Dataset](https://www.kaggle.com/datasets/muhamedumarjamil/house-price-prediction-dataset)

---

## 🛠️ Dataset & Data Preprocessing

The initial dataset contained **10,000 properties** across 5 distinct features: `square feet`, `number of rooms`, `age`, `distance to city (km)`, and `price`.

### Data Cleaning Rationale:
1.  **Negative Value Correction:** 38 properties featuring unrealistic negative prices were corrected using absolute values to maintain data integrity.
2.  **Outlier Removal:** Using the Interquartile Range (IQR) method, 83 outliers in `square feet` and 33 outliers in `price` were detected. A combined outlier mask safely removed 102 rows (1.02% of data), yielding a final clean set of **9,898 rows**.
3.  **Standardization:** Applied a `MinMaxScaler` to normalize numerical variables to a uniform $[0, 1]$ range, ensuring equal weight distribution during training.

---

## 📊 Model Performance & Validation

Multiple models were trained and benchmarked using $R^2$, Root Mean Squared Error (RMSE), and Mean Absolute Error (MAE).

### Performance Metrics Comparison
| Model | Train $R^2$ | Test $R^2$ | Overfitting Gap | Train RMSE | Test RMSE | Train MAE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | 0.9551 | 0.9575 | -0.0024 | 0.2017 | 0.1975 | 0.0407 | 0.0390 |
| **Ridge Regression ($\alpha=0.1$)** | **0.9551** | **0.9575** | **-0.0024** | **0.2017** | **0.1975** | **0.0407** | **0.0390** |
| **Lasso Regression ($\alpha=0.01$)** | 0.9479 | 0.9503 | -0.0024 | 0.2172 | 0.2135 | 0.0472 | 0.0456 |
| **Decision Tree (Max Depth)** | 0.9664 | 0.9153 | 0.0511 | 0.0000 | 0.2788 | 0.0305 | 0.0777 |

> **Key Takeaway:** Regularized linear models achieved the best performance. **Ridge Regression ($\alpha=0.1$)** provided the optimal regularized variance balance, explaining **95.8%** of the test variance with an average error of only **6.3%**.

---

## ⚖️ Bias-Variance Trade-off Analysis
To demonstrate model complexity constraints, Decision Trees were tested across varying maximum depths:

*   **Depth < 5 (Underfitting):** High bias, low variance ($R^2 \approx 0.32$ to $0.63$).
*   **Depth 5–15 (Optimal Fit):** Balanced trade-off window. At Depth 10, the gap is minimal (0.0064) with a strong Test $R^2$ of 0.9068.
*   **Depth > 15 (Overfitting):** Low bias, high variance. An unlimited tree achieves a perfect $1.0000$ training score but drops significantly to $0.9153$ on testing due to a severe overfitting gap ($0.0847$).

---

## 💡 Feature Importance & SHAP Insights

Based on linear regression coefficients, the real-world factors influence prices as follows:

| Feature | Coefficient | Impact Direction | Strategic Meaning |
| :--- | :---: | :---: | :--- |
| **Square feet** | `3.9867` | 🟢 Positive | Most critical asset driver; impacts value 4x more than extra rooms. |
| **Distance to city (km)** | `-1.4516` | 🔴 Negative | Location penalty; each additional km reduces property value by $\approx1.5\%$. |
| **Number of rooms** | `0.9936` | 🟢 Positive | Moderate positive value add. |
| **Age** | `-0.9863` | 🔴 Negative | Natural depreciation of $\approx1\%$ per calendar year. |

### SHAP (SHapley Additive exPlanations) Deep-Dive:
*   **Interactions:** Location penalties strictly accelerate on properties with high structural square footage.
*   **Threshold Effects:** Structural depreciation effects exponentially spike after a property surpasses 30 years of age.

---

## 📈 Model Diagnostics (Assumptions Met)
*   **Linearity:** Confirmed via consistent linear trends mapped in partial dependence plots.
*   **Independence:** No visible residual autocorrelation observed.
*   **Homoscedasticity:** Residual variance remains uniformly constant across all independent predictions.
*   **Normality:** The error distribution maps normally around a mean $\approx 0$, showing trivial variations only at extreme outer tails.

---

## 🚀 Business Recommendations & Deployment Strategy

1.  **Immediate Deployment:** Serve the calibrated Ridge Regression model to generate fast, baseline pricing appraisals.
2.  **Productization:** Package the prediction logic into an interactive Web API interface for operational real estate applications.
3.  **Active Governance:** Maintain an $A/B$ validation loop comparing live machine predictions against expert appraiser values. Refresh model weights quarterly.

### Future Architectural Enhancements
*   **Feature Engineering:** Model non-linearities by adding size $\times$ location interaction parameters.
*   **Advanced Models:** Test Ensemble frameworks (such as Random Forests and Gradient Boosting) or Bayesian Regressions to map model uncertainty parameters.
*   **Data Scaling:** Scrape structural micro-indicators like crime metrics, local school district boundaries, and macroeconomic market indices.
