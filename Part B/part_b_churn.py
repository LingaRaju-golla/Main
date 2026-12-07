"""
Part B churn prediction workflow.
Place this script in your Part B project folder beside:
  subscribers.csv
  recharges.csv

Run in VS Code terminal:
  python part_b_churn.py

IMPORTANT:
- This script assumes recharge columns: subscriber_id, recharge_date, status.
  If your CSV uses different names, edit RECHARGE_* below after checking columns.
- It excludes the two known leakage columns from all deployable models.
- Test set is only used for final evaluation and export.
"""
from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
SUBSCRIBERS_PATH = ROOT / "subscribers.csv"
RECHARGES_PATH = ROOT / "recharges.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Update these if your recharges.csv column names differ.
RECHARGE_ID = "subscriber_id"
RECHARGE_DATE = "recharge_date"
RECHARGE_STATUS = "status"
SUCCESS_VALUE = "success"
FAILED_VALUE = "failed"
TARGET = "churned"
ID_COL = "subscriber_id"
CUTOFF = pd.Timestamp("2026-03-31")
START = CUTOFF - pd.DateOffset(months=6)

numeric_features = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m",
    "n_failed_6m", "recency_days"
]
categorical_features = ["city", "plan_id", "payment_mode", "auto_renew"]
leakage_cols = ["closure_request_logged", "next_cycle_recharge_inr"]

def main():
    subscribers = pd.read_csv(SUBSCRIBERS_PATH)
    recharges = pd.read_csv(RECHARGES_PATH)
    print("Subscriber/recharge shapes:", subscribers.shape, recharges.shape)
    print("Recharge columns:", recharges.columns.tolist())

    # Parse dates and create as-of-date recharge features.
    recharges[RECHARGE_DATE] = pd.to_datetime(recharges[RECHARGE_DATE], errors="coerce")
    recent = recharges[
        (recharges[RECHARGE_DATE] > START) &
        (recharges[RECHARGE_DATE] <= CUTOFF)
    ].copy()
    status = recent[RECHARGE_STATUS].astype(str).str.strip().str.lower()
    success = recent[status == SUCCESS_VALUE.lower()]
    failed = recent[status == FAILED_VALUE.lower()]

    success_counts = success.groupby(RECHARGE_ID).size().rename("n_success_6m")
    failed_counts = failed.groupby(RECHARGE_ID).size().rename("n_failed_6m")
    last_success = success.groupby(RECHARGE_ID)[RECHARGE_DATE].max()

    recharge_features = pd.concat([success_counts, failed_counts], axis=1)
    recharge_features["recency_days"] = (CUTOFF - last_success).dt.days
    recharge_features = recharge_features.reset_index().rename(columns={RECHARGE_ID: ID_COL})

    df = subscribers.merge(recharge_features, on=ID_COL, how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0)
    print("Rows:", len(df), "| churners:", int(df[TARGET].sum()),
          "| churn rate:", round(df[TARGET].mean() * 100, 2), "%")
    print("Missing recency:", int(df["recency_days"].isna().sum()))

    # Confirm requested leakage fields exist and are not in deployable X.
    missing = [c for c in numeric_features + categorical_features + [TARGET, ID_COL]
               if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in subscribers data: {missing}")
    if not set(leakage_cols).issubset(df.columns):
        print("Note: one or both leakage columns not found; leakage experiment skipped.")

    y = df[TARGET].astype(int)
    ids = df[ID_COL].copy()
    X = df[numeric_features + categorical_features].copy()

    # First 20% test; then 25% of remaining validation => 60/20/20.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25,
        stratify=y_trainval, random_state=42
    )
    test_ids = ids.loc[X_test.index]
    print("Split sizes:", len(X_train), len(X_val), len(X_test))
    print("Split churners:", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features)
    ])
    # Fit transform only on train; assert no missing output.
    transformed_train = preprocessor.fit_transform(X_train)
    transformed_val = preprocessor.transform(X_val)
    assert not np.isnan(transformed_train.toarray() if hasattr(transformed_train, "toarray") else transformed_train).any()
    feature_names = preprocessor.get_feature_names_out()
    print("Encoded feature count:", len(feature_names))
    print("Train learned median age:", preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_[numeric_features.index("age")])
    print("Train scaler tenure mean:", preprocessor.named_transformers_["num"].named_steps["scaler"].mean_[numeric_features.index("tenure_months")])
    print("Full data tenure mean:", df["tenure_months"].mean())

    # Leakage demonstration: include leaked columns only in this validation experiment.
    if set(leakage_cols).issubset(df.columns):
        leak_num = numeric_features + ["next_cycle_recharge_inr"]
        leak_cat = categorical_features + ["closure_request_logged"]
        X_leak = df[leak_num + leak_cat].copy()
        XL_trainval, XL_test, _, _ = train_test_split(
            X_leak, y, test_size=0.2, stratify=y, random_state=42
        )
        XL_train, XL_val, yL_train, yL_val = train_test_split(
            XL_trainval, y_trainval, test_size=0.25,
            stratify=y_trainval, random_state=42
        )
        leak_pre = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), leak_num),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("encoder", OneHotEncoder(handle_unknown="ignore"))]), leak_cat)
        ])
        leak_pipe = Pipeline([("prep", leak_pre),
                              ("model", RandomForestClassifier(n_estimators=100, random_state=42))])
        leak_pipe.fit(XL_train, yL_train)
        lp = leak_pipe.predict(XL_val)
        print("LEAKAGE experiment accuracy/F1:",
              accuracy_score(yL_val, lp), f1_score(yL_val, lp))

    # Baseline
    base_pred = np.zeros(len(y_val), dtype=int)
    print("Baseline validation accuracy/F1:",
          accuracy_score(y_val, base_pred), f1_score(y_val, base_pred))

    log_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ])
    log_pipe.fit(X_train, y_train)
    log_pred = log_pipe.predict(X_val)
    print("Logistic validation accuracy/precision/recall/F1:",
          accuracy_score(y_val, log_pred), precision_score(y_val, log_pred, zero_division=0),
          recall_score(y_val, log_pred, zero_division=0), f1_score(y_val, log_pred))

    for name, estimator in [
        ("DecisionTree", DecisionTreeClassifier(random_state=42)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42))
    ]:
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        print(name, "train accuracy:", accuracy_score(y_train, pipe.predict(X_train)),
              "validation F1:", f1_score(y_val, pipe.predict(X_val)))

    # Tree depth sweep
    depth_rows = []
    for depth in range(1, 11):
        tree = Pipeline([("preprocessor", preprocessor),
                         ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))])
        tree.fit(X_train, y_train)
        depth_rows.append({"max_depth": depth,
                           "train_accuracy": accuracy_score(y_train, tree.predict(X_train)),
                           "validation_f1": f1_score(y_val, tree.predict(X_val))})
    pd.DataFrame(depth_rows).to_csv(OUT / "tree_depth_sweep.csv", index=False)
    print("Tree depth sweep saved to outputs/tree_depth_sweep.csv")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    log_search = GridSearchCV(
        log_pipe, {"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1", cv=cv, n_jobs=-1, return_train_score=False
    )
    log_search.fit(X_train, y_train)
    print("Logistic best params/mean/std:",
          log_search.best_params_, log_search.best_score_,
          log_search.cv_results_["std_test_score"][log_search.best_index_])

    rf_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(random_state=42))
    ])
    rf_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    }
    rf_search = GridSearchCV(rf_pipe, rf_grid, scoring="f1", cv=cv, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    print("RF grid combinations/fits:", 45, 225)
    print("RF best params/mean/std:",
          rf_search.best_params_, rf_search.best_score_,
          rf_search.cv_results_["std_test_score"][rf_search.best_index_])

    # Validation threshold search only; test untouched until final evaluation.
    threshold_values = np.round(np.arange(0.10, 0.901, 0.05), 2)
    def threshold_curve(model):
        prob = model.predict_proba(X_val)[:, 1]
        rows = []
        for t in threshold_values:
            pred = (prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
            rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                         "cost_inr": 1200 * fn + 300 * fp})
        curve = pd.DataFrame(rows)
        return curve, curve.loc[curve["cost_inr"].idxmin()]

    log_curve, log_choice = threshold_curve(log_search.best_estimator_)
    rf_curve, rf_choice = threshold_curve(rf_search.best_estimator_)
    log_curve.to_csv(OUT / "logistic_validation_cost_curve.csv", index=False)
    rf_curve.to_csv(OUT / "rf_validation_cost_curve.csv", index=False)
    print("Logistic validation cheapest threshold:", log_choice.to_dict())
    print("RF validation cheapest threshold:", rf_choice.to_dict())

    # Choose solely by validation cost; if tied, prefer higher validation F1.
    if rf_choice["cost_inr"] <= log_choice["cost_inr"]:
        selected_model = rf_search.best_estimator_
        selected_threshold = float(rf_choice["threshold"])
        selected_name = "RandomForest"
    else:
        selected_model = log_search.best_estimator_
        selected_threshold = float(log_choice["threshold"])
        selected_name = "LogisticRegression"
    print("Selected using validation cost:", selected_name, selected_threshold)

    # Test evaluation once after model and threshold are fixed.
    test_prob = selected_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel()
    test_cost = 1200 * fn + 300 * fp
    print("FINAL TEST metrics:", {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "F1": f1_score(y_test, test_pred), "cost_INR": int(test_cost)
    })

    # Persist selected pipeline + decision threshold.
    model_path = OUT / "churn_model.joblib"
    joblib.dump({"model": selected_model, "threshold": selected_threshold,
                 "selected_model_name": selected_name}, model_path)
    loaded = joblib.load(model_path)
    assert np.array_equal(selected_model.predict_proba(X_test),
                          loaded["model"].predict_proba(X_test))
    print("Reload reproduces probabilities exactly.")

    scores = pd.DataFrame({
        "subscriber_id": test_ids.values,
        "churn_probability": test_prob,
        "churned": y_test.values
    })
    scores.to_csv(OUT / "test_scores.csv", index=False)
    print("Saved outputs/churn_model.joblib and outputs/test_scores.csv",
          "| test_scores shape:", scores.shape)

if __name__ == "__main__":
    main()
