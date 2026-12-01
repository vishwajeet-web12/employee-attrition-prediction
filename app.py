from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from lime.lime_tabular import LimeTabularExplainer

from pipeline import (
    load_data,
    encode_features,
    split_and_balance,
    train_models,
    evaluate_model,
    retention_flags,
    preprocess_for_prediction,
)

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="Employee Attrition XAI Dashboard", page_icon="📊", layout="wide")


def get_class1_shap(explainer, X_frame):
    sv = explainer.shap_values(X_frame)
    if isinstance(sv, list):
        return sv[1]
    if sv.ndim == 3:
        return sv[:, :, 1]
    return sv


def get_class1_shap_single(explainer, instance_row):
    sv = explainer.shap_values(instance_row)
    ev = explainer.expected_value
    if isinstance(sv, list):
        return sv[1][0], float(np.array(ev[1]))
    if sv.ndim == 3:
        return sv[0, :, 1], float(np.array(ev)[1])
    ev_arr = np.array(ev).ravel()
    base = ev_arr[1] if ev_arr.size > 1 else ev_arr[0]
    return sv[0], float(base)


@st.cache_data
def get_data():
    df = load_data(BASE_DIR / "data" / "employee_attrition.csv")
    X, y = encode_features(df)
    return df, X, y


@st.cache_resource
def get_models(X, y):
    X_train, X_test, y_train, y_test = split_and_balance(X, y)
    models = train_models(X_train, y_train)
    return models, X_train, X_test, y_train, y_test


@st.cache_resource
def get_tree_explainer(_model, model_name):
    return shap.TreeExplainer(_model)


@st.cache_resource
def get_lime_explainer(_X_train):
    return LimeTabularExplainer(
        _X_train.values,
        feature_names=_X_train.columns.tolist(),
        class_names=["No", "Yes"],
        mode="classification",
    )


df, X, y = get_data()
models, X_train, X_test, y_train, y_test = get_models(X, y)

with st.sidebar:
    st.header("📊 Attrition XAI")
    st.caption("Explainable ML dashboard for HR retention analytics")
    st.divider()
    st.metric("Total Employees", len(df))
    st.metric("Attrition Rate", f"{df['Attrition'].mean()*100:.1f}%")
    st.metric("Test Set Size", len(X_test))
    st.divider()
    st.write("**Models available**")
    st.write("- Random Forest")
    st.write("- Gradient Boosting Machine")
    st.divider()
    st.caption("Built with scikit-learn, imbalanced-learn (SMOTE), SHAP & LIME.")

st.title("Explainable AI for Employee Attrition Prediction")
st.caption("Random Forest & GBM ensemble models, with SHAP + LIME explainability and an HR-actionable retention layer.")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview", "Model Performance", "Global Explainability (SHAP)",
    "Individual Explainability (SHAP + LIME)", "Retention Action List", "Predict on New Data"
])

# ================= TAB 1: OVERVIEW =================
with tab1:
    st.subheader("Dataset Overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Employees", len(df))
    c2.metric("Attrition Rate", f"{df['Attrition'].mean()*100:.1f}%")
    c3.metric("Features Used", X.shape[1])

    col1, col2 = st.columns(2)
    with col1:
        st.write("Attrition class balance:")
        st.bar_chart(df["Attrition"].map({0: "No", 1: "Yes"}).value_counts())
    with col2:
        st.write("Attrition rate by department (%):")
        dept_rate = df.groupby("Department")["Attrition"].mean().sort_values(ascending=False) * 100
        st.bar_chart(dept_rate)

    st.write("Attrition rate by job role (%):")
    role_rate = df.groupby("JobRole")["Attrition"].mean().sort_values(ascending=False) * 100
    st.bar_chart(role_rate)

    st.write("Sample of the raw data:")
    st.dataframe(df.head(20), width="stretch")

# ================= TAB 2: MODEL PERFORMANCE =================
with tab2:
    st.subheader("Model Comparison")
    model_choice = st.selectbox("Select model", list(models.keys()), key="perf_model")
    threshold = st.slider("Classification threshold", 0.1, 0.9, 0.5, 0.05)

    model = models[model_choice]
    res = evaluate_model(model, X_test, y_test, threshold=threshold)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{res['accuracy']*100:.1f}%")
    c2.metric("Sensitivity", f"{res['sensitivity']*100:.1f}%")
    c3.metric("Specificity", f"{res['specificity']*100:.1f}%")
    c4.metric("AUC-ROC", f"{res['auc']:.3f}")

    col1, col2 = st.columns(2)
    with col1:
        st.write("Confusion Matrix")
        fig, ax = plt.subplots()
        ax.imshow(res["confusion_matrix"], cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, res["confusion_matrix"][i, j], ha="center", va="center", fontsize=14)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["No", "Yes"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["No", "Yes"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.write("ROC Curve — both models")
        fig2, ax2 = plt.subplots()
        for name, m in models.items():
            r = evaluate_model(m, X_test, y_test)
            ax2.plot(r["fpr"], r["tpr"], label=f"{name} (AUC={r['auc']:.3f})")
        ax2.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
        ax2.legend()
        st.pyplot(fig2)
        plt.close(fig2)

# ================= TAB 3: GLOBAL SHAP =================
with tab3:
    st.subheader("Global Feature Importance (SHAP)")
    shap_model_choice = st.selectbox("Select model", list(models.keys()), key="shap_model")
    model = models[shap_model_choice]

    explainer = get_tree_explainer(model, shap_model_choice)
    sample = X_test.sample(min(200, len(X_test)), random_state=42)
    sv = get_class1_shap(explainer, sample)

    view_mode = st.radio(
        "Chart type",
        ["Bar (average impact)", "Beeswarm (impact + value spread)"],
        horizontal=True,
    )

    plt.figure()
    if view_mode.startswith("Bar"):
        shap.summary_plot(sv, sample, plot_type="bar", show=False)
    else:
        shap.summary_plot(sv, sample, show=False)
    fig3 = plt.gcf()
    st.pyplot(fig3)
    plt.close(fig3)

    st.caption("Bar chart: which features matter most on average. Beeswarm: how each feature's actual value (color) pushes predictions up or down for individual employees.")

# ================= TAB 4: INDIVIDUAL EXPLAINABILITY =================
with tab4:
    st.subheader("Why Was This Employee Flagged?")
    exp_model_choice = st.selectbox("Select model", list(models.keys()), key="exp_model")
    model = models[exp_model_choice]

    preview_labels = [
        f"Row {i} — Age {int(row.get('Age', 0))}, "
        f"OverTime={'Yes' if row.get('OverTime_Yes', 0) == 1 else 'No'}, "
        f"JobSatisfaction={int(row.get('JobSatisfaction', 0))}, "
        f"Income={int(row.get('MonthlyIncome', 0))}"
        for i, (_, row) in enumerate(X_test.iterrows())
    ]
    row_idx = st.selectbox(
        "Select an employee (test set)",
        range(len(X_test)),
        format_func=lambda i: preview_labels[i],
    )

    instance = X_test.iloc[row_idx].values
    prob = model.predict_proba([instance])[0][1]
    st.metric("Predicted Attrition Probability", f"{prob*100:.1f}%")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**SHAP waterfall — feature contributions**")
        explainer = get_tree_explainer(model, exp_model_choice)
        vals, base = get_class1_shap_single(explainer, X_test.iloc[[row_idx]])
        shap_expl = shap.Explanation(
            values=vals,
            base_values=base,
            data=X_test.iloc[row_idx].values,
            feature_names=X_test.columns.tolist(),
        )
        plt.figure()
        shap.plots.waterfall(shap_expl, show=False, max_display=8)
        fig_w = plt.gcf()
        st.pyplot(fig_w)
        plt.close(fig_w)

    with col2:
        st.write("**LIME — local approximation**")
        lime_explainer = get_lime_explainer(X_train)
        explanation = lime_explainer.explain_instance(
            instance, model.predict_proba, num_features=8
        )
        fig4 = explanation.as_pyplot_figure()
        st.pyplot(fig4)
        plt.close(fig4)

    st.caption("Blue/positive bars support the predicted class; red/negative bars argue against it. SHAP and LIME can highlight slightly different top features since they measure contribution differently — noting where they agree is a strong sign the reasoning is robust.")

# ================= TAB 5: RETENTION LIST =================
with tab5:
    st.subheader("HR-Actionable Retention List")
    ret_model_choice = st.selectbox("Select model", list(models.keys()), key="ret_model")
    model = models[ret_model_choice]
    ret_threshold = st.slider("Attrition probability cutoff", 0.1, 0.9, 0.5, 0.05, key="ret_slider")

    y_prob = model.predict_proba(X_test)[:, 1]
    flagged = retention_flags(X_test, y_prob, threshold=ret_threshold)

    counts = flagged["RetentionFlag"].value_counts()
    c1, c2 = st.columns(2)
    c1.metric("High Priority", int(counts.get("High Priority", 0)))
    c2.metric("Standard Monitoring", int(counts.get("Standard Monitoring", 0)))

    high_priority = flagged[flagged["RetentionFlag"] == "High Priority"].sort_values(
        "AttritionProbability", ascending=False
    )
    st.write("Employees flagged for a retention conversation:")
    st.dataframe(high_priority, width="stretch")

    csv = high_priority.to_csv(index=False).encode("utf-8")
    st.download_button("Download retention list as CSV", csv, "retention_list.csv", "text/csv")

# ================= TAB 6: PREDICT ON NEW DATA =================
with tab6:
    st.subheader("Upload a CSV for Prediction")
    st.caption("Upload any employee CSV with the same columns as the IBM HR Attrition dataset (minus the Attrition column, if you don't have it). Missing category values are handled automatically.")

    pred_model_choice = st.selectbox("Select model", list(models.keys()), key="pred_model")
    model = models[pred_model_choice]
    pred_threshold = st.slider("Attrition probability cutoff", 0.1, 0.9, 0.5, 0.05, key="pred_slider")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            raw_new = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(raw_new)} rows. Preview:")
            st.dataframe(raw_new.head(10), width="stretch")

            X_new = preprocess_for_prediction(raw_new, X_train.columns)
            y_prob_new = model.predict_proba(X_new)[:, 1]

            results = retention_flags(X_new, y_prob_new, threshold=pred_threshold)
            results_display = pd.concat(
                [
                    raw_new.drop(columns=["Attrition"], errors="ignore").reset_index(drop=True),
                    results[["AttritionProbability", "PredictedAttrition", "RetentionFlag"]].reset_index(drop=True),
                ],
                axis=1,
            )

            st.success(f"Predictions generated for {len(results_display)} employees.")

            counts = results_display["RetentionFlag"].value_counts()
            c1, c2 = st.columns(2)
            c1.metric("High Priority", int(counts.get("High Priority", 0)))
            c2.metric("Standard Monitoring", int(counts.get("Standard Monitoring", 0)))

            st.write("Full results:")
            st.dataframe(
                results_display.sort_values("AttritionProbability", ascending=False),
                width="stretch",
            )

            out_csv = results_display.to_csv(index=False).encode("utf-8")
            st.download_button("Download predictions as CSV", out_csv, "predictions.csv", "text/csv")

        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Could not process this file: {e}")
    else:
        st.info("No file uploaded yet. Once you upload a CSV, predictions will appear here.")