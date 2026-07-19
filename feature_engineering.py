import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


print("--- Loading Cleaned Data ---")
df = pd.read_csv('cleaned_spotify_songs.csv')

df['lyrics'] = df['lyrics'].fillna('No Lyrics')
print(f"Original Cleaned Data Shape: {df.shape}\n")


print("--- Processing Date, Categorical Encoding & Scaling ---")


df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
median_year = df['release_date'].dt.year.median()
median_month = df['release_date'].dt.month.median()

df['release_year'] = df['release_date'].dt.year.fillna(median_year).astype(int)
df['release_month'] = df['release_date'].dt.month.fillna(median_month).astype(int)


df = pd.get_dummies(df, columns=['album_type'], prefix='album_type', dtype=int)


heading_cols = [
   'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness',
   'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 
   'duration_ms', 'time_signature'
]

scaler = StandardScaler()
cols_to_scale = heading_cols + [
    'popularity', 'avg_artist_popularity', 'log_copies', 
    'log_total_artist_followers', 'release_year', 'release_month'
]


cols_to_scale = [col for col in cols_to_scale if col in df.columns]

scaled_features = scaler.fit_transform(df[cols_to_scale])
scaled_cols_names = [f"scaled_{col}" for col in cols_to_scale]
df_scaled = pd.DataFrame(scaled_features, columns=scaled_cols_names, index=df.index)


df = pd.concat([df, df_scaled], axis=1)


columns_to_remove = ['release_date'] + cols_to_scale
columns_to_remove = [col for col in columns_to_remove if col in df.columns]
df = df.drop(columns=columns_to_remove)

print(f"Shape after integrated steps processing: {df.shape}\n")


print("--- Feature Creation ---")


df['feature_party_vibe'] = df['scaled_danceability'] * df['scaled_energy']


df['feature_mood_intensity'] = df['scaled_valence'] * df['scaled_energy']


df['feature_audio_complexity'] = df['scaled_speechiness'] * df['scaled_acousticness']

print(f"Shape after creation: {df.shape}\n")



print("--- Feature Selection ---")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

exclude_cols = ['rank', 'popularity', 'scaled_popularity', 'explicit']
features_to_analyze = [col for col in numeric_cols if col not in exclude_cols]

target = 'scaled_popularity'
correlation_matrix = df[features_to_analyze + [target]].corr()
target_correlations = correlation_matrix[target].abs().sort_values(ascending=False)

top_5_features = target_correlations.iloc[1:6].index.tolist()

print("Top 5 Most Relevant Features based on Statistical Test:")
print(target_correlations.head(6))
print(f"\nSelected Best Features: {top_5_features}\n")



df_simplified = df.copy()

print("\n")

print(f"Final Dataset Shape: {df_simplified.shape}")


df_simplified.to_csv('feature_engineered_spotify.csv', index=False)
