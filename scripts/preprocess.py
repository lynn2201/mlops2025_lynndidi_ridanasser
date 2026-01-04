"""
Preprocessing script
- Load raw train/test CSV
- Basic cleaning (missing values, invalid rows)
- Convert datetime columns
- Save cleaned datasets
"""

import pandas as pd


def load_data(train_path: str, test_path: str):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


def basic_cleaning(train_df: pd.DataFrame, test_df: pd.DataFrame):

    # 1) Drop identifier
    if "id" in train_df.columns:
        train_df = train_df.drop(columns=["id"])
    if "id" in test_df.columns:
        test_df = test_df.drop(columns=["id"])

    # 2) Convert datetime columns
    if "pickup_datetime" in train_df.columns:
        train_df["pickup_datetime"] = pd.to_datetime(train_df["pickup_datetime"], errors="coerce")
    if "dropoff_datetime" in train_df.columns:
        train_df["dropoff_datetime"] = pd.to_datetime(train_df["dropoff_datetime"], errors="coerce")

    if "pickup_datetime" in test_df.columns:
        test_df["pickup_datetime"] = pd.to_datetime(test_df["pickup_datetime"], errors="coerce")

    # 3) Remove invalid rows (TRAIN only)
    if "trip_duration" in train_df.columns:
        train_df = train_df[(train_df["trip_duration"] > 0) &
                             (train_df["trip_duration"] <= 24 * 60 * 60)]

    # passenger count rules
    if "passenger_count" in train_df.columns:
        train_df = train_df[(train_df["passenger_count"] > 0) &
                             (train_df["passenger_count"] <= 6)]
    if "passenger_count" in test_df.columns:
        test_df = test_df[(test_df["passenger_count"] > 0) &
                           (test_df["passenger_count"] <= 6)]

    # coordinate rules (NYC bounds)
    lat_min, lat_max = 40.5, 41.0
    lon_min, lon_max = -74.5, -73.5

    for df in [train_df, test_df]:
        df = df[df["pickup_latitude"].between(lat_min, lat_max)]
        df = df[df["pickup_longitude"].between(lon_min, lon_max)]
        df = df[df["dropoff_latitude"].between(lat_min, lat_max)]
        df = df[df["dropoff_longitude"].between(lon_min, lon_max)]
        df = df[(df["pickup_latitude"] != 0) & (df["pickup_longitude"] != 0)]
        df = df[(df["dropoff_latitude"] != 0) & (df["dropoff_longitude"] != 0)]

    # drop missing values
    train_df = train_df.dropna()
    test_df = test_df.dropna()

    return train_df, test_df


def save_outputs(train_df, test_df, out_train, out_test):
    train_df.to_csv(out_train, index=False)
    test_df.to_csv(out_test, index=False)


def main():
    train_path = "data/train.csv"
    test_path = "data/test.csv"

    out_train = "data/train_clean.csv"
    out_test = "data/test_clean.csv"

    train_df, test_df = load_data(train_path, test_path)
    train_df, test_df = basic_cleaning(train_df, test_df)
    save_outputs(train_df, test_df, out_train, out_test)

    print("Saved:", out_train, "and", out_test)


if __name__ == "__main__":
    main()

