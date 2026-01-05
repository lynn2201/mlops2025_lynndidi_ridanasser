import os
import joblib
import pandas as pd


def main():
    model_path = "outputs/models/ridge_model.joblib"
    test_path = "data/test_features.csv"
    out_path = "outputs/predictions.csv"

    model = joblib.load(model_path)
    X_test = pd.read_csv(test_path)

    preds = model.predict(X_test)

    # Create submission-like output (id not available anymore in features)
    out_df = pd.DataFrame({"trip_duration": preds})
    out_df.to_csv(out_path, index=False)

    print("Saved predictions to:", out_path)


if __name__ == "__main__":
    main()

