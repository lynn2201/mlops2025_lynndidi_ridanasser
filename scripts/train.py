import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_log_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor


def rmsle(y_true, y_pred) -> float:
    # clip negative predictions to 0 for RMSLE safety
    y_pred = y_pred.clip(lower=0)
    return mean_squared_log_error(y_true, y_pred) ** 0.5


def main():
    train_path = "data/train_features.csv"
    df = pd.read_csv(train_path)

    # target
    y = df["trip_duration"]
    X = df.drop(columns=["trip_duration"])

    # split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2 models (required)
    models = {
        "ridge": Ridge(alpha=1.0, random_state=42),
        "random_forest": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }

    results = {}
    best_name = None
    best_score = float("inf")
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = pd.Series(model.predict(X_val))
        score = rmsle(y_val.reset_index(drop=True), preds)

        results[name] = {"rmsle": score}

        if score < best_score:
            best_score = score
            best_name = name
            best_model = model

    # save best model
    model_path = os.path.join("outputs", "models", "best_model.joblib")
    joblib.dump(best_model, model_path)

    # save metrics
    metrics_path = os.path.join("outputs", "metrics", "metrics.json")
    payload = {"best_model": best_name, "results": results}
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2)

    print("Best model:", best_name, "RMSLE:", best_score)
    print("Saved model to:", model_path)
    print("Saved metrics to:", metrics_path)


if __name__ == "__main__":
    main()

