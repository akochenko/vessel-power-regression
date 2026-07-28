import os
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import PolynomialFeatures

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'vessel_data.csv')

# Load the data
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

# Data Transformation: Create additional features
df_cleaned['sea_currents_speed'] = np.sqrt(df_cleaned['current_ucomp']**2 + df_cleaned['current_vcomp']**2)
df_cleaned['sea_currents_angle'] = np.degrees(np.arctan2(df_cleaned['current_vcomp'], df_cleaned['current_ucomp']))

# Adjust the angle to be in the range [0, 360)
df_cleaned['sea_currents_angle'] = df_cleaned['sea_currents_angle'] % 360

# Convert direction to radians for vector calculations
df_cleaned['direction_radians'] = np.radians(df_cleaned['direction'])

# Calculate SOG vector components
df_cleaned['SOG_ucomp'] = df_cleaned['speed_overground'] * np.cos(df_cleaned['direction_radians'])
df_cleaned['SOG_vcomp'] = df_cleaned['speed_overground'] * np.sin(df_cleaned['direction_radians'])

# Calculate resultant vector components
df_cleaned['resultant_ucomp'] = df_cleaned['SOG_ucomp'] + df_cleaned['current_ucomp']
df_cleaned['resultant_vcomp'] = df_cleaned['SOG_vcomp'] + df_cleaned['current_vcomp']

# Calculate speed through water (STW) and angle
df_cleaned['stw'] = np.sqrt(df_cleaned['resultant_ucomp']**2 + df_cleaned['resultant_vcomp']**2)
df_cleaned['stw_angle'] = np.degrees(np.arctan2(df_cleaned['resultant_vcomp'], df_cleaned['resultant_ucomp']))

# Adjust the angle to be in the range [0, 360)
df_cleaned['stw_angle'] = df_cleaned['stw_angle'] % 360

# Define numeric columns including 'power'
numeric_columns = df.select_dtypes(include=[np.number]).columns

# Plot before and after cleaning for each numeric feature
for column in numeric_columns:
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6), sharey=True)
    
    sns.boxplot(data=df, y=column, ax=axes[0])
    axes[0].set_title(f'Before Cleaning - {column}')
    axes[0].grid(True)
    
    sns.boxplot(data=df_cleaned, y=column, ax=axes[1])
    axes[1].set_title(f'After Cleaning - {column}')
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.show()

# Prepare the data for modeling
X = df_cleaned[['stw']]  # Feature: speed through water
y = df_cleaned['power']  # Target: power

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the linear regression model
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

# Make predictions on the testing set with linear regression
y_pred_linear = linear_model.predict(X_test)

# Evaluate the linear regression model
mse_linear = mean_squared_error(y_test, y_pred_linear)
mae_linear = mean_absolute_error(y_test, y_pred_linear)
mape_linear = mean_absolute_percentage_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print(f'Linear Regression:')
print(f'Mean Squared Error: {mse_linear}')
print(f'Mean Absolute Error: {mae_linear}')
print(f'Mean Absolute Percentage Error: {mape_linear}')
print(f'R^2 Score: {r2_linear}')


# Plot the results of linear regression
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred_linear, color='red', linewidth=2, label='Predicted - Linear')
plt.xlabel('Speed Through Water (stw)')
plt.ylabel('Power')
plt.legend()
plt.title('Linear Regression')
plt.show()

# Polynomial Regression
poly_features = PolynomialFeatures(degree=2)
X_poly = poly_features.fit_transform(X)

X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(X_poly, y, test_size=0.2, random_state=42)

# Initialize and train the polynomial regression model
poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train_poly)

# Make predictions on the testing set with polynomial regression
y_pred_poly = poly_model.predict(X_test_poly)

# Evaluate the polynomial regression model
mse_poly = mean_squared_error(y_test_poly, y_pred_poly)
mae_poly = mean_absolute_error(y_test_poly, y_pred_poly)
mape_poly = mean_absolute_percentage_error(y_test_poly, y_pred_poly)
r2_poly = r2_score(y_test_poly, y_pred_poly)

print(f'\nPolynomial Regression:')
print(f'Mean Squared Error: {mse_poly}')
print(f'Mean Absolute Error: {mae_poly}')
print(f'Mean Absolute Percentage Error: {mape_poly}')
print(f'R^2 Score: {r2_poly}')

# Plot the results of polynomial regression
plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, y_pred_poly, color='green', linewidth=2, label='Predicted - Polynomial')
plt.xlabel('Speed Through Water (stw)')
plt.ylabel('Power')
plt.legend()
plt.title('Polynomial Regression')
plt.show()
