import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'vessel_data.csv')


# Load the dataset from CSV file
file_path = DATA_PATH
df = pd.read_csv(file_path)

# Drop the 'Unnamed: 0' column
df.drop(columns=['Unnamed: 0'], inplace=True)

# Inspect the data
print(df.head())
print(df.describe())
print(df.isnull().sum())

# Handle missing values for numeric columns only
numeric_columns = df.select_dtypes(include=[np.number]).columns
df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

# Remove rows where speed_overground is greater than 24 knots
df = df[df['speed_overground'] <= 24]

# Identify wind speed column
wind_speed_column = 'comb_wind_swell_wave_height'

# Remove outliers using Z-score for numeric columns except wind speed
numeric_columns_excluding_wind = numeric_columns.drop(wind_speed_column)
z_scores = stats.zscore(df[numeric_columns_excluding_wind])
abs_z_scores = np.abs(z_scores)
filtered_entries = (abs_z_scores < 3).all(axis=1)
df_cleaned = df[filtered_entries].copy()

# Re-include wind speed column without filtering outliers
df_cleaned.loc[:, wind_speed_column] = df.loc[filtered_entries, wind_speed_column]

# Remove outliers using IQR method for numeric columns except wind speed
Q1 = df_cleaned[numeric_columns_excluding_wind].quantile(0.25)
Q3 = df_cleaned[numeric_columns_excluding_wind].quantile(0.75)
IQR = Q3 - Q1
filtered_entries_iqr = ~((df_cleaned[numeric_columns_excluding_wind] < (Q1 - 1.5 * IQR)) | (df_cleaned[numeric_columns_excluding_wind] > (Q3 + 1.5 * IQR))).any(axis=1)
df_cleaned = df_cleaned[filtered_entries_iqr].copy()

# Re-include wind speed column without filtering outliers
# Combine both masks on the original index. `filtered_entries` is indexed on
# `df` while `filtered_entries_iqr` is indexed on the already-filtered
# `df_cleaned`, so they cannot be combined with `&` directly.
combined_mask = filtered_entries.copy()
combined_mask[filtered_entries] = filtered_entries_iqr.to_numpy()
df_cleaned.loc[:, wind_speed_column] = df.loc[combined_mask, wind_speed_column]

# Convert 'datetime' column to datetime format
df_cleaned['datetime'] = pd.to_datetime(df_cleaned['datetime'])

# Create a scatter plot of angle (direction) against speed through water (stw)
plt.figure(figsize=(12, 6))  # Adjust the figure size as needed
plt.scatter(df_cleaned['stw'], df_cleaned['direction'], color='b', alpha=0.5)

# Adding labels and title
plt.title('Angle (Direction) vs. Speed Through Water (stw)')
plt.xlabel('Speed Through Water (stw)')
plt.ylabel('Angle (Direction)')
plt.grid(True)

# Show the plot
plt.tight_layout()
plt.show()

