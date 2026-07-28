import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'vessel_data.csv')


# Load the dataset from CSV file
file_path = DATA_PATH
df = pd.read_csv(file_path)

# Convert 'datetime' column to datetime format
df['datetime'] = pd.to_datetime(df['datetime'])

# Handle missing values for numeric columns only
numeric_columns = df.select_dtypes(include=[np.number]).columns
df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())

# Remove outliers using Z-score for numeric columns
z_scores = stats.zscore(df[numeric_columns])
abs_z_scores = np.abs(z_scores)
filtered_entries = (abs_z_scores < 3).all(axis=1)
df_cleaned = df[filtered_entries].copy()

# Remove outliers using IQR method for numeric columns
Q1 = df_cleaned[numeric_columns].quantile(0.25)
Q3 = df_cleaned[numeric_columns].quantile(0.75)
IQR = Q3 - Q1
filtered_entries_iqr = ~((df_cleaned[numeric_columns] < (Q1 - 1.5 * IQR)) | (df_cleaned[numeric_columns] > (Q3 + 1.5 * IQR))).any(axis=1)
df_cleaned = df_cleaned[filtered_entries_iqr].copy()

# Convert 'datetime' to Unix timestamp for plotting
df_cleaned['timestamp'] = df_cleaned['datetime'].apply(lambda x: x.timestamp())

# Create a 3D plot
fig = plt.figure(figsize=(12, 8))  # Adjust the figure size as needed
ax = fig.add_subplot(111, projection='3d')

# Plotting latitude, longitude, and timestamp
sc = ax.scatter(df_cleaned['timestamp'], df_cleaned['latitude'], df_cleaned['longitude'], c=df_cleaned['longitude'], cmap='viridis', marker='o')

# Adding labels and title
ax.set_title('3D Plot of Latitude, Longitude, and Time')
ax.set_xlabel('Time')
ax.set_ylabel('Latitude')
ax.set_zlabel('Longitude')

# Adding color bar to indicate longitude values
cbar = plt.colorbar(sc, ax=ax, shrink=0.5, aspect=5)
cbar.set_label('Longitude')

# Formatting the time axis
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda num, _: pd.to_datetime(num, unit='s').strftime('%Y-%m-%d %H:%M:%S')))
ax.xaxis.labelpad = 20  # Push the time label down

plt.tight_layout()
plt.show()
