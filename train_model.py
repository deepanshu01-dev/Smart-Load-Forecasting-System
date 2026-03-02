import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib


df = pd.read_csv("delhi_power_load_dataset1.csv")  # your cleaned dataset

# Combine Date and Time into datetime
df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
df = df.set_index('datetime')

# Fill missing numeric values
numeric_cols = ['Temperature (°C)', 'Humidity (%)', 'Wind Speed (km/h)', 'Rain (mm)', 'Load (MW)']
df[numeric_cols] = df[numeric_cols].interpolate(method='time').fillna(method='bfill').fillna(method='ffill')

# Feature engineering
df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['month'] = df.index.month

# Lag features
df['lag_1'] = df['Load (MW)'].shift(1)
df['lag_24'] = df['Load (MW)'].shift(24)
df['rolling_3'] = df['Load (MW)'].rolling(3).mean()
df['rolling_24'] = df['Load (MW)'].rolling(24).mean()

# Fill lagged features
df.fillna(method='bfill', inplace=True)

# Prepare features and target
feature_cols = [
    'hour', 'dayofweek', 'month', 'Temperature (°C)', 'Humidity (%)', 
    'Wind Speed (km/h)', 'Rain (mm)', 'Public Holiday', 'Weekly Holiday', 
    'Festival', 'Low Development Area (%)', 'Medium Development Area (%)', 
    'High Development Area (%)', 'lag_1', 'lag_24', 'rolling_3', 'rolling_24'
]

X = df[feature_cols]
y = df['Load (MW)']

# Save feature order for Flask app
joblib.dump(feature_cols, "model_features.pkl")

# Train-test split (time series: no shuffle)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)


model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f}")
print(f"R2: {r2:.3f}")
print(f"Min Load: {y.min():.1f}")
print(f"Max Load: {y.max():.1f}")


joblib.dump(model, "smart_load_model.pkl")
print("Model Saved Successfully!")