## Explainable AI for Employee Attrition Prediction

![Python](https://img.shields.io/badge/Python-3.12+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ensemble-orange)
![Explainability](https://img.shields.io/badge/XAI-SHAP%20%2B%20LIME-green)

A system that predicts which employees are likely to leave, explains why each prediction was made, and turns those explanations into a prioritized HR retention list. It is deployed as an interactive Streamlit dashboard.

💻 **Source Code:** [vishwajeet-web12/employee-attrition-prediction](https://github.com/vishwajeet-web12/employee-attrition-prediction)

🔗 **Live Demo:** [Employee Attrition XAI Dashboard](https://employee-attrition-prediction-ewkhetjtvsqvczgqcffjkn.streamlit.app/)

## Why this project

Most attrition models are black boxes: they output a risk score, but HR cannot act on a score it cannot justify. This project combines accurate ensemble models with two independent explanation methods (SHAP and LIME), then converts the explanations into a concrete action list for HR.

## Features

- Two ensemble models compared side by side: Random Forest and Gradient Boosting Machine
- Class imbalance handled with SMOTE, applied to the training set only
- Adjustable decision threshold with a live sensitivity/specificity trade-off
- Global explainability with SHAP (bar chart and beeswarm)
- Per-employee explainability with a SHAP waterfall and LIME, shown side by side
- Rule-based retention layer that flags high-priority employees
- Upload your own CSV to score new employees and download the predictions

## Dashboard tabs

| Tab | What it does |
|---|---|
| Overview | Dataset size, attrition rate, attrition by department and job role |
| Model Performance | RF vs GBM metrics, confusion matrix, ROC curves, live threshold slider |
| Global Explainability (SHAP) | Bar chart or beeswarm of the strongest attrition drivers |
| Individual Explainability | Pick any employee and see SHAP waterfall and LIME side by side |
| Retention Action List | High-priority employees with a CSV download |
| Predict on New Data | Upload a CSV and get probabilities and retention flags |

## Screenshots

| Confusion matrices | ROC comparison |
|---|---|
| ![Confusion matrices](screenshots/confusion_matrices.png) | ![ROC](screenshots/roc.png) |

| Global SHAP importance | SHAP waterfall (one employee) |
|---|---|
| ![SHAP bar](screenshots/shap_bar.png) | ![SHAP waterfall](screenshots/shap_waterfall.png) |

## Pipeline

1. **Clean:** drop constant and ID columns (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`)
2. **Engineer:** add `TenureRatio = YearsAtCompany / (TotalWorkingYears + 1)`
3. **Encode:** one-hot encode categorical columns
4. **Split:** 80/20 stratified train/test split
5. **Balance:** SMOTE on the training set only
6. **Train:** Random Forest (300 trees) and GBM (200 estimators, learning rate 0.1, depth 3)
7. **Evaluate:** accuracy, precision, recall, F1, specificity, AUC-ROC at an adjustable threshold
8. **Explain:** SHAP (global and local) and LIME (local)
9. **Act:** rule-based retention flag

## Results

Held-out test set of 294 employees (47 actual leavers).

| Metric (threshold 0.5) | Random Forest | GBM |
|---|---|---|
| Accuracy | 86.4% | 86.1% |
| Precision | 62.1% | 59.4% |
| Recall (sensitivity) | 38.3% | 40.4% |
| F1 score | 0.474 | 0.481 |
| Specificity | 95.5% | 94.7% |
| AUC-ROC | 0.826 | 0.822 |

Lowering the threshold to 0.3 trades specificity for recall:

| Metric (threshold 0.3) | Random Forest | GBM |
|---|---|---|
| Accuracy | 76.2% | 84.4% |
| Precision | 36.8% | 50.9% |
| Recall (sensitivity) | 68.1% | 59.6% |
| F1 score | 0.478 | 0.549 |
| Specificity | 77.7% | 89.1% |

AUC-ROC does not depend on the threshold. The two models score almost the same (0.826 vs 0.822), so the dashboard exposes the threshold as a slider rather than fixing one cutoff.

Accuracy alone is misleading here because about 84% of employees stay. Recall, F1 and AUC-ROC are the more meaningful measures.

## Explainability

- **SHAP** gives global feature importance and a per-employee waterfall. The strongest drivers across both models are `OverTime`, `MonthlyIncome`, `JobSatisfaction`, `Department` and `YearsWithCurrManager`.
- **LIME** fits a simple local model around one employee. Because SHAP and LIME rest on different mathematics, agreement between them is evidence that the model's reasoning is robust.

## Retention rule

```
IF OverTime == "Yes" AND JobSatisfaction <= 2 AND MonthlyIncome < median(MonthlyIncome)
THEN  High Priority (retention conversation needed)
ELSE  Standard Monitoring
```

On the test set this flags 12 of 294 employees (4.1%). The rule is independent of the probability threshold, so the shortlist stays stable when the slider moves.

## Quick start

```bash
git clone https://github.com/vishwajeet-web12/employee-attrition-prediction.git
cd employee-attrition-prediction
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

To try the upload tab, use `data/sample_upload_for_testing.csv`. The file needs the original dataset's columns, with or without `Attrition`.

## Project structure

```
.
├── app.py                 # Streamlit dashboard (6 tabs)
├── pipeline.py            # Data prep, models, evaluation, retention rule
├── requirements.txt
├── data/
│   ├── employee_attrition.csv
│   └── sample_upload_for_testing.csv
└── screenshots/           # Images used in this README
```

## Deployment

The app is deployed on Streamlit Community Cloud from the `main` branch, with `app.py` as the entry point. Dependencies come from `requirements.txt`. Both models are trained on first load, so the first start after a sleep can take a minute.

## Technical notes

- SHAP returns different array shapes for Random Forest (3D) and GBM (2D), including the base value. Helper functions normalize both so the dashboard works with either model.
- Uploaded CSVs are aligned to the training columns with `reindex(..., fill_value=0)`, so files missing some categories still score correctly.
- Data loading and model training are cached with `st.cache_data` and `st.cache_resource`, so they run once per session. The SHAP and LIME explainers are cached the same way.
- File paths are resolved from the location of `app.py`, so the app runs the same locally and on the server.

## Limitations and future work

- Evaluation uses a single train/test split. K-fold cross-validation would give more stable estimates.
- No hyperparameter search was run. Grid or random search could improve both models.
- The IBM HR dataset is synthetic, so results should be validated on real HR data before any real-world use.
- Precision and F1 are not yet shown in the dashboard's Model Performance tab.

## Dataset

[IBM HR Analytics Employee Attrition and Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset): 1,470 employees, 35 features. A fictional dataset created by IBM data scientists.

## Author

**Vishwajeet**, B.Tech Computer Science Engineering
