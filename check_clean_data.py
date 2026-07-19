import pandas as pd


df = pd.read_csv('cleaned_spotify_songs.csv')
df_cleaned = df.copy()



missing_data = df.isnull().sum()


missing_only = missing_data[missing_data > 0]

print("--- (Missing Values)  ---")
if len(missing_only) == 0:
    print("Data is clean! No missing values found.")
else:
    print(missing_only)
print("\n")



