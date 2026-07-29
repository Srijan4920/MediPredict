# HealthTrack Analytics: Hospital Data & Patient Outcome Prediction System

## 📌 Project Overview
HealthTrack Analytics is an end-to-end Data Science and Machine Learning project designed to analyze hospital records, extract critical operational insights, and predict patient outcomes. The project transitions from deep Exploratory Data Analysis (EDA) to a multi-target Machine Learning pipeline, culminating in an interactive Streamlit web dashboard for real-time inference.

The primary goals of this project are:
1. **Understand Patient Demographics & Financials:** Analyze treatment costs, length of stay (LOS), and patient satisfaction.
2. **Identify Risk Factors:** Determine which medical conditions lead to the highest costs and readmission rates.
3. **Predictive Modeling:** Build a robust Machine Learning pipeline to simultaneously predict 6 different patient metrics (Readmission, Outcome, Cost Level, Satisfaction, LOS Category, and Condition).

---

## 🚀 Key Features

*   **Deep Exploratory Data Analysis:** Includes advanced statistical testing (ANOVA, Kruskal-Wallis, Chi-Square), outlier detection via IQR, and complex multivariate visualizations using Seaborn.
*   **Multi-Task Machine Learning Pipeline:** A centralized preprocessing and modeling engine that trains Logistic Regression, Decision Trees, and K-Nearest Neighbors (KNN) models across 6 unique prediction tasks.
*   **Data Leakage Prevention:** Dynamic feature dropping ensures models cannot "cheat" by using target-derived features during training.
*   **Interactive Web Dashboard:** A Streamlit application featuring runtime model caching, dynamic user inputs, model ensembling (Majority Voting), and real-time visual performance reports.

---

## 🛠️ Technology Stack

*   **Language:** Python 3.x
*   **Data Manipulation:** Pandas, NumPy
*   **Data Visualization:** Matplotlib, Seaborn
*   **Statistical Testing:** SciPy
*   **Machine Learning:** Scikit-Learn (Logistic Regression, Decision Tree, KNN, Preprocessing)
*   **Web Framework:** Streamlit

---

## 📂 Project Structure

```text
📁 EDA/
│
├── 📄 hospital data analysis.csv       # The raw dataset (984 records, 10 features)
│
├── 📓 eda.ipynb                        # Comprehensive, deep-dive Exploratory Data Analysis
├── 📓 eda_basic.ipynb                  # Beginner-friendly EDA focusing on core visualizations
│
├── 📓 ml_pipeline.ipynb                # ML architecture & training for 6 prediction tasks
│
├── 🐍 app.py                           # Streamlit Interactive Dashboard
│
└── 📄 README.md                        # Project documentation (this file)
```

---

## 📊 Key Analytical Insights

1. **Class Imbalance Identified:** The `Readmission` target is heavily imbalanced (73% No, 27% Yes), requiring specialized handling (`class_weight='balanced'`) during model training to prevent biased predictions.
2. **Cost Skewness:** Treatment costs are heavily right-skewed. While the median cost is `$6,000`, complex conditions drive the mean up to `$8,367`, with maximum costs reaching `$25,000`.
3. **High-Risk Conditions:** Patients admitted for Cancer and Heart Attacks show significantly higher readmission rates and overall treatment costs compared to trauma or acute conditions.
4. **Age & Satisfaction Correlation:** A strong negative correlation (-0.75) was found between Age and Satisfaction Score, indicating that elderly patients generally report lower satisfaction rates.

---

## 💻 How to Run the Application Locally

**1. Clone the repository / Navigate to the folder**
Open your terminal or command prompt and navigate to the project directory:
```bash
cd path/to/your/folder/EDA
```

**2. Install Dependencies**
Ensure you have the required Python libraries installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy streamlit
```

**3. Run the Streamlit Dashboard**
Execute the following command to launch the web application:
```bash
streamlit run app.py
```
*The dashboard will automatically open in your default web browser.*

---

## 🤖 Future Enhancements
*   Integrate ensemble boosting algorithms (e.g., XGBoost, LightGBM) for higher accuracy.
*   Implement SHAP (SHapley Additive exPlanations) for model interpretability.
*   Incorporate SMOTE to better handle minority class oversampling in readmission tasks.
*   Utilize `GridSearchCV` for automated hyperparameter tuning.
