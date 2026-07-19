import pandas as pd
import numpy as np


print("--- Loading Raw Data ---")
df = pd.read_csv('top-10k-spotify-songs-2025-07-detailed .csv')
df_cleaned = df.copy()


missing_data = df.isnull().sum()
missing_only = missing_data[missing_data > 0]
print("--- (Missing Values Before Cleaning) ---")
print(missing_only)
print("\n")


heading_cols = [
   'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness',
   'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 
   'duration_ms', 'time_signature'
]


for col in heading_cols: 
    median_val = df_cleaned[col].median()
    df_cleaned[col] = df_cleaned[col].fillna(median_val)


df_cleaned['album_name'] = df_cleaned['album_name'].fillna('Unknown')
df_cleaned['main_genres'] = df_cleaned['main_genres'].fillna('Unknown')
df_cleaned['lyrics'] = df_cleaned['lyrics'].fillna('No Lyrics')



df_cleaned['copies'] = np.log1p(df_cleaned['copies'])
df_cleaned['total_artist_followers'] = np.log1p(df_cleaned['total_artist_followers'])


for_set_limits = ['loudness', 'duration_ms', 'speechiness', 'tempo']
for col in for_set_limits:
    lower_bound = df_cleaned[col].quantile(0.01)
    upper_bound = df_cleaned[col].quantile(0.99)
    df_cleaned[col] = np.clip(df_cleaned[col], lower_bound, upper_bound)



df_cleaned.to_csv('cleaned_spotify_songs.csv', index=False)
print(f"Data cleaning complete! Pure Cleaned Dataset Shape: {df_cleaned.shape}")