import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, accuracy_score
from imblearn.over_sampling import SMOTE

DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]


def load_data(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)
    df["Attrition"] = df["Attrition"].map({"No": 0, "Yes": 1})
    return df


def encode_features(df):
    y = df["Attrition"]
    X = df.drop(columns=["Attrition"])
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    X_enc = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    return X_enc, y


def preprocess_for_prediction(raw_df, reference_columns):
    df = raw_df.copy()
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")
    if "Attrition" in df.columns:
        df = df.drop(columns=["Attrition"])

    required = ["YearsAtCompany", "TotalWorkingYears"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded file is missing required column(s): {', '.join(missing)}")

    df["TenureRatio"] = df["YearsAtCompany"] / (df["TotalWorkingYears"] + 1)
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df_enc = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    df_enc = df_enc.reindex(columns=reference_columns, fill_value=0)
    return df_enc


def split_and_balance(X, y, test_size=0.2, seed=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    sm = SMOTE(random_state=seed)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
    return X_train_bal, X_test, y_train_bal, y_test


def train_models(X_train, y_train, seed=42):
    rf = RandomForestClassifier(n_estimators=300, random_state=seed)
    rf.fit(X_train, y_train)

    gbm = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=seed)
    gbm.fit(X_train, y_train)

    return {"Random Forest": rf, "GBM": gbm}


def evaluate_model(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    return {
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "auc": auc,
        "fpr": fpr,
        "tpr": tpr,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def retention_flags(df_test, y_prob, threshold=0.5):
    out = df_test.copy()
    out["AttritionProbability"] = y_prob
    out["PredictedAttrition"] = (y_prob >= threshold).astype(int)
    income_median = out["MonthlyIncome"].median()
    flag = (
        (out["OverTime_Yes"] == 1)
        & (out["JobSatisfaction"] <= 2)
        & (out["MonthlyIncome"] < income_median)
    )
    out["RetentionFlag"] = flag.map({True: "High Priority", False: "Standard Monitoring"})
    return out


if __name__ == "__main__":
    df = load_data("data/employee_attrition.csv")
    X, y = encode_features(df)
    X_train, X_test, y_train, y_test = split_and_balance(X, y)
    models = train_models(X_train, y_train)

    for name, model in models.items():
        res = evaluate_model(model, X_test, y_test)
        print(name)
        print(" accuracy:", round(res["accuracy"], 3))
        print(" sensitivity:", round(res["sensitivity"], 3))
        print(" specificity:", round(res["specificity"], 3))
        print(" auc:", round(res["auc"], 3))
        print()

    best_model = models["GBM"]
    y_prob = best_model.predict_proba(X_test)[:, 1]
    flagged = retention_flags(X_test, y_prob)
    print(flagged["RetentionFlag"].value_counts())
