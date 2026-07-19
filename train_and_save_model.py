import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier


def main():
    # Files produced by your pipeline
    engineered_csv = "feature_engineered_spotify.csv"

    if not os.path.exists(engineered_csv):
        raise FileNotFoundError(
            f"'{engineered_csv}' not found. Run feature_engineering.py first."
        )

    df = pd.read_csv(engineered_csv)

    # Target
    # Your feature_engineering.py drops raw 'popularity' and keeps scaled_popularity.
    # Reconstruct Hit label from scaled_popularity threshold:
    # popularity >= 80  <=>  scaled_popularity >= scaled_value_for_80.
    # We approximate scaled_value_for_80 using dataset stats for popularity.
    if "popularity" in df.columns:
        df["Hit"] = (df["popularity"] >= 80).astype(int)
    elif "scaled_popularity" in df.columns:
        # Load cleaned dataset to compute scaling stats (mean/std) used for popularity.
        if not os.path.exists("cleaned_spotify_songs.csv"):
            raise FileNotFoundError("cleaned_spotify_songs.csv not found; run datacleaning.py")
        df_raw = pd.read_csv("cleaned_spotify_songs.csv")
        if "popularity" not in df_raw.columns:
            raise ValueError("Expected 'popularity' column in cleaned_spotify_songs.csv")
        mu = df_raw["popularity"].mean()
        sigma = df_raw["popularity"].std(ddof=0) or 1.0
        scaled_for_80 = (80.0 - mu) / sigma
        df["Hit"] = (df["scaled_popularity"] >= scaled_for_80).astype(int)
    else:
        raise ValueError("Expected 'popularity' or 'scaled_popularity' column in feature_engineered_spotify.csv")


    # Match your earlier training drop list (best-effort)
    drop_cols = [
        "track_name",
        "track_id",
        "artist_names",
        "artist_ids",
        "album_name",
        "album_id",
        "isrc",
        "lyrics",
        "artist_genres",
        "main_genres",
        "duration",
        "rank",
        "popularity",
        "scaled_popularity",
        "release_date",
        "explicit",
    ]

    df_model = df.drop(columns=drop_cols, errors="ignore")

    if "Hit" not in df_model.columns:
        raise ValueError("Hit column missing after drop")

    X = df_model.drop("Hit", axis=1)
    y = df_model["Hit"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
    )

    rf_model.fit(X_train_imp, y_train)

    # Save model + metadata.
    # Important: app_frontend.py currently expects spotify_rf_model.pkl only.
    # To keep it simple, we save just the model.
    joblib.dump(rf_model, "spotify_rf_model.pkl")
    print("Saved: spotify_rf_model.pkl")


if __name__ == "__main__":
    main()

