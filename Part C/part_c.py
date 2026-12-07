"""Part C: subscriber segmentation, spend prediction and revenue-at-risk ranking."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

ROOT = Path(__file__).resolve().parent
CLEAN = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

CLUSTER_FEATURES = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
                  "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
                  "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def load_data():
    """Load the Part A clean subscriber table and validate required columns."""
    path = CLEAN / "subscribers.csv"
    df = pd.read_csv(path)
    required = set(CLUSTER_FEATURES + SPEND_FEATURES + ["subscriber_id", "churned", "next_cycle_recharge_inr"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required Part A columns: {sorted(missing)}")
    return df


def run_clustering(df):
    """Fit K-means for K=2..8, select K=4, profile clusters and assign all subscribers."""
    scaler = StandardScaler()
    X = scaler.fit_transform(df[CLUSTER_FEATURES])
    rows = []
    models = {}
    for k in range(2, 9):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(X)
        models[k] = model
        rows.append({"K": k, "inertia": model.inertia_, "silhouette": silhouette_score(X, labels)})
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "kmeans_scores.csv", index=False)
    chosen_k = 4
    model = models[chosen_k]
    prof = df.copy()
    prof["segment_id"] = model.labels_
    profile = prof.groupby("segment_id").agg(
        size=("subscriber_id", "size"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean")
    ).reset_index()
    at_risk_id = int(profile.loc[profile.churn_rate.idxmax(), "segment_id"])
    premium_id = int(profile.loc[profile.mean_monthly_recharge_inr.idxmax(), "segment_id"])
    names, actions = {}, {}
    for _, row in profile.iterrows():
        sid = int(row.segment_id)
        if sid == at_risk_id:
            names[sid] = "At-Risk"
            actions[sid] = "Prioritise retention outreach and resolve service issues."
        elif sid == premium_id:
            names[sid] = "Premium"
            actions[sid] = "Protect high-value revenue with proactive relationship care."
        elif row.mean_tenure_months >= profile.mean_tenure_months.median():
            names[sid] = "Established"
            actions[sid] = "Encourage renewal and relevant add-on adoption."
        else:
            names[sid] = "Engaged"
            actions[sid] = "Monitor engagement and recommend suitable packs."
    profile["segment_name"] = profile.segment_id.map(names)
    profile["recommended_action"] = profile.segment_id.map(actions)
    profile.to_csv(OUT / "segment_profile.csv", index=False)
    segment_out = pd.DataFrame({
        "subscriber_id": df.subscriber_id,
        "segment_id": model.labels_,
        "segment_name": pd.Series(model.labels_).map(names)
    })
    segment_out.to_csv(OUT / "segments.csv", index=False)

    # Hand assignment: scale the new subscriber with the fitted scaler and measure each centroid.
    new_sub = pd.DataFrame([{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520
    }], columns=CLUSTER_FEATURES)
    new_scaled = scaler.transform(new_sub)
    distances = np.sqrt(((model.cluster_centers_ - new_scaled[0]) ** 2).sum(axis=1))
    nearest_id = int(np.argmin(distances))
    predicted_id = int(model.predict(new_scaled)[0])
    assert nearest_id == predicted_id
    distance_table = pd.DataFrame({
        "segment_id": range(chosen_k),
        "segment_name": [names[i] for i in range(chosen_k)],
        "distance": distances
    }).sort_values("distance")
    distance_table.to_csv(OUT / "new_subscriber_distances.csv", index=False)
    return scores, profile, distance_table, scaler, model


def run_spend_model(df):
    """Train and compare Linear, Ridge and Lasso spend models on non-churned subscribers."""
    active = df.loc[df.churned == 0].copy()
    X = active[SPEND_FEATURES]
    y = active["next_cycle_recharge_inr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    assert len(X_train) == 1508 and len(X_test) == 378, (len(X_train), len(X_test))
    results = []
    fitted = {}
    for name, estimator in [
        ("LinearRegression", LinearRegression()),
        ("Ridge", Ridge()),
        ("Lasso", Lasso(max_iter=10000))
    ]:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        if name == "LinearRegression":
            pipe.fit(X_train, y_train)
            best_alpha = np.nan
            cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean())
        else:
            search = GridSearchCV(
                pipe,
                {"model__alpha": ALPHAS},
                cv=5,
                scoring="r2",
                n_jobs=-1
            )
            search.fit(X_train, y_train)
            pipe = search.best_estimator_
            best_alpha = search.best_params_["model__alpha"]
            cv_r2 = search.best_score_
        pred = pipe.predict(X_test)
        results.append({
            "model": name,
            "best_alpha": best_alpha,
            "cv_r2": cv_r2,
            "test_r2": r2_score(y_test, pred),
            "test_mae": mean_absolute_error(y_test, pred),
            "test_rmse": mean_squared_error(y_test, pred) ** 0.5
        })
        fitted[name] = pipe
    pd.DataFrame(results).to_csv(OUT / "spend_model_results.csv", index=False)

    corr_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr = df[corr_cols].corr()
    corr.to_csv(OUT / "viewing_correlations.csv")
    pairs = []
    for i, a in enumerate(corr_cols):
        for b in corr_cols[i + 1:]:
            value = corr.loc[a, b]
            if abs(value) > 0.9:
                pairs.append({"feature_1": a, "feature_2": b, "correlation": value})
    pd.DataFrame(pairs).to_csv(OUT / "high_correlations.csv", index=False)

    # Lasso exact-zero coefficients on standardised features.
    lasso = fitted["Lasso"].named_steps["model"]
    zero_features = [f for f, coef in zip(SPEND_FEATURES, lasso.coef_) if coef == 0.0]
    (OUT / "lasso_zero_coefficients.txt").write_text("\n".join(zero_features) + "\n")

    # Stability experiment uses the prescribed five 80% subsamples and alpha=30 for Ridge.
    linear_coefs, ridge_coefs = [], []
    for k in range(5):
        xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[xs.index]
        lp = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(xs, ys)
        rp = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))]).fit(xs, ys)
        j = SPEND_FEATURES.index("hours_watched_per_week")
        linear_coefs.append(lp.named_steps["model"].coef_[j])
        ridge_coefs.append(rp.named_steps["model"].coef_[j])
    stability = {
        "linear_hours_coefficient_std_ddof0": float(np.std(linear_coefs, ddof=0)),
        "ridge_alpha30_hours_coefficient_std_ddof0": float(np.std(ridge_coefs, ddof=0)),
        "linear_coefficients": linear_coefs,
        "ridge_coefficients": ridge_coefs
    }
    (OUT / "stability.json").write_text(json.dumps(stability, indent=2))
    return results, corr, pairs, zero_features, stability, fitted["Ridge"]


def build_revenue_priority(df, ridge_pipeline):
    """Combine Part B test churn probabilities with Ridge spend predictions and save top 15."""
    scores_path = OUT / "test_scores.csv"
    if not scores_path.exists():
        raise FileNotFoundError(
            "Part B prerequisite missing: outputs/test_scores.csv. Complete Part B first, then rerun part_c.py."
        )
    scores = pd.read_csv(scores_path)
    required = {"subscriber_id", "churn_probability", "churned"}
    if not required.issubset(scores.columns):
        raise ValueError(f"test_scores.csv must contain {sorted(required)}")
    if len(scores) != 480:
        raise ValueError(f"Expected 480 Part B test rows, found {len(scores)}")
    test = scores.merge(df, on=["subscriber_id", "churned"], how="left", validate="one_to_one")
    if test[SPEND_FEATURES].isna().any().any():
        raise ValueError("Missing spend-model features in Part B test subscriber rows")
    test["predicted_next_recharge_inr"] = ridge_pipeline.predict(test[SPEND_FEATURES])
    test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
    segments = pd.read_csv(OUT / "segments.csv")
    test = test.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left", validate="one_to_one")
    priority = test.nlargest(15, "revenue_at_risk_inr")[
        ["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
         "revenue_at_risk_inr", "segment_name", "churned"]
    ].copy()
    priority.to_csv(OUT / "retention_priority.csv", index=False)
    return priority


def main():
    """Run all Part C analyses and create required segment and priority outputs."""
    df = load_data()
    scores, profile, distances, scaler, kmeans = run_clustering(df)
    results, corr, pairs, zeros, stability, ridge = run_spend_model(df)
    print("K-means results:\n", scores.to_string(index=False))
    print("\nK=4 segment profile:\n", profile.to_string(index=False))
    print("\nNew subscriber distances (hand calculation):\n", distances.to_string(index=False))
    print("\nSpend model results:\n", pd.DataFrame(results).to_string(index=False))
    print("\nCorrelation matrix:\n", corr.to_string())
    print("\nPairs with |correlation| > 0.9:\n", pd.DataFrame(pairs).to_string(index=False))
    print("\nLasso zero coefficients:", zeros)
    print("\nStability (population std, ddof=0):", json.dumps(stability, indent=2))
    if (OUT / "test_scores.csv").exists():
        priority = build_revenue_priority(df, ridge)
        print("\nTop-15 revenue at risk total:", round(priority.revenue_at_risk_inr.sum(), 2))
        print("Top-15 actually churned:", int(priority.churned.sum()))
    else:
        print("\nRevenue-at-risk ranking not run: outputs/test_scores.csv from Part B is required.")
        print("Complete Part B, copy its 480-row test_scores.csv into outputs/, then rerun python part_c.py.")
    print("\nPart C analysis outputs created in outputs/.")


if __name__ == "__main__":
    main()
